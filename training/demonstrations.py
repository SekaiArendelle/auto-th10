"""Load complete memory trajectories without inventing missing game history.

Only dataset schema 2 carries the velocity and frame information needed to
reconstruct the features seen by the online adapter. A recorded action supplies
one preferred label; it provides no evidence that other movements were safe.
"""

import json
import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO

import numpy as np

from auto_th10 import EnemyBullet, EnemyLaser, Observation, Point, Rect, Snapshot

from .dataset import SCHEMA_VERSION
from .rl.actions import ActionSpec, encode_action
from .rl.dagger import DaggerBuffer, DaggerSample
from .rl.features import FeatureSpec, MemoryFeatureEncoder, bomb_is_available

_ROW_FIELDS = frozenset(
    (
        "schema_version", "episode", "step", "observation", "action", "reward",
        "next_observation", "terminated", "frames",
    )
)
_SNAPSHOT_FIELDS = frozenset(
    (
        "player", "score", "power", "lives", "game_over", "enemies",
        "enemy_bullets", "enemy_lasers", "resources",
    )
)
_POINT_FIELDS = frozenset(("x", "y"))
_RECT_FIELDS = _POINT_FIELDS | {"width", "height"}


@dataclass(frozen=True, slots=True)
class DemonstrationSourceSummary:
    """Local episode identifiers and final retention for one ordered source."""

    path: Path
    transitions: int
    retained_samples: int
    episodes: int
    completed_episodes: int
    incomplete_episodes: tuple[int, ...]
    frames: int

    @property
    def discarded_samples(self) -> int:
        return self.transitions - self.retained_samples


@dataclass(frozen=True, slots=True)
class DemonstrationSummary:
    """Counts include evictions; multi-source incomplete IDs are global ordinals.

    Single-source episode IDs retain their original meaning. ``sources`` always
    reports local IDs alongside paths, including when several files start at 0.
    """

    transitions: int
    retained_samples: int
    episodes: int
    completed_episodes: int
    incomplete_episodes: tuple[int, ...]
    frames: int
    sources: tuple[DemonstrationSourceSummary, ...] = ()

    @property
    def discarded_samples(self) -> int:
        return self.transitions - self.retained_samples


def fingerprint_inputs(paths: Sequence[Path]) -> dict[Path, str]:
    """Capture input identities before loading, preserving package fingerprints."""
    from .trajectories import dataset_fingerprint

    return {path: dataset_fingerprint(path) for path in paths}


def verify_input_fingerprints(fingerprints: Mapping[Path, str]) -> None:
    """Reject changes across the entire load, including earlier selected sources."""
    from .trajectories import dataset_fingerprint

    for path, expected in fingerprints.items():
        if dataset_fingerprint(path) != expected:
            raise ValueError(f"{path}: input changed during loading")


def load_demonstrations(
    path: Path | Sequence[Path],
    *,
    feature_spec: FeatureSpec,
    capacity: int = 100_000,
) -> DaggerBuffer:
    """Load memory packages/JSONL/GZ in source order, reporting partials/evictions."""
    buffer, summary = load_demonstrations_with_summary(
        path, feature_spec=feature_spec, capacity=capacity
    )
    for source in summary.sources:
        if source.incomplete_episodes:
            warnings.warn(
                f"incomplete final episode {source.incomplete_episodes[0]} in {source.path}; "
                "its recorded prefix is usable for supervision",
                UserWarning,
                stacklevel=2,
            )
    if summary.discarded_samples:
        warnings.warn(
            f"demonstration capacity retained {summary.retained_samples} of "
            f"{summary.transitions} transitions from {path}; "
            f"evicted {summary.discarded_samples} samples; "
            "sources (retained/total): " + "; ".join(
                f"{source.path}: {source.retained_samples}/{source.transitions}"
                for source in summary.sources
            ),
            UserWarning,
            stacklevel=2,
        )
    return buffer


def load_demonstrations_with_summary(
    path: Path | Sequence[Path],
    *,
    feature_spec: FeatureSpec,
    capacity: int = 100_000,
) -> tuple[DaggerBuffer, DemonstrationSummary]:
    """Append independent sources to one bounded aggregate in the supplied order.

    Ordering files does not establish real chronology between recordings. Each
    source reconstructs its own history and may end with one incomplete episode.
    """
    if isinstance(path, Path):
        paths = (path,)
    elif isinstance(path, Sequence) and not isinstance(path, (str, bytes)):
        paths = tuple(path)
    else:
        raise TypeError("demonstrations must be a Path or an ordered sequence of Paths")
    if not paths or any(not isinstance(source, Path) for source in paths):
        raise ValueError("demonstrations require at least one Path")
    buffer = DaggerBuffer(capacity)
    sources = [
        _append_demonstrations(source, buffer=buffer, feature_spec=feature_spec)
        for source in paths
    ]
    remaining = len(buffer)
    for index in range(len(sources) - 1, -1, -1):
        retained = min(remaining, sources[index].transitions)
        sources[index] = replace(sources[index], retained_samples=retained)
        remaining -= retained
    incomplete = []
    offset = 0
    for source in sources:
        if source.incomplete_episodes:
            incomplete.append(
                source.incomplete_episodes[0] if len(sources) == 1
                else offset + source.episodes - 1
            )
        offset += source.episodes
    return buffer, DemonstrationSummary(
        transitions=sum(source.transitions for source in sources),
        retained_samples=len(buffer),
        episodes=offset,
        completed_episodes=sum(source.completed_episodes for source in sources),
        incomplete_episodes=tuple(incomplete),
        frames=sum(source.frames for source in sources),
        sources=tuple(sources),
    )


@contextmanager
def _open_demonstration_text(path: Path) -> Iterator[TextIO]:
    from .trajectories import open_trajectory_text

    try:
        with open_trajectory_text(path, expected_kind="memory") as stream:
            yield stream
    except EOFError as error:
        raise ValueError(f"{path}: {error}") from error


def _append_demonstrations(
    path: Path, *, buffer: DaggerBuffer, feature_spec: FeatureSpec
) -> DemonstrationSourceSummary:
    """Stream one source into the shared buffer without serializing feature tensors."""
    encoder = MemoryFeatureEncoder(feature_spec)
    movement_choices = ActionSpec().movement_choices
    previous_episode: int | None = None
    previous_index = -1
    previous_next: Snapshot | None = None
    pending: DaggerSample | None = None
    frames_since_bomb: int | None = None
    previous_movement: int | None = None
    movement_age = 0
    episode_frames = 0
    transitions = 0
    episodes = 0
    completed = 0
    total_frames = 0

    with _open_demonstration_text(path) as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                raw = json.loads(
                    line,
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError(
                        "only schema 2 complete memory transitions are supported; "
                        "schema 1 and legacy/2024 labels lack frame deltas or "
                        "bullet velocities and cannot be filled with zeroes"
                    )
                row = _object(raw, _ROW_FIELDS, "transition")
                _integer(row["schema_version"], "schema_version", minimum=2)
                episode = _integer(row["episode"], "episode", minimum=0)
                index = _integer(row["step"], "step", minimum=0)
                frames = _integer(row["frames"], "frames", minimum=0)
                terminated = _boolean(row["terminated"], "terminated")
                reward = _number(row["reward"], "reward")
                action = encode_action(_integer(row["action"], "action", minimum=0))
                observation = _snapshot(row["observation"], "observation")
                next_observation = _snapshot(row["next_observation"], "next_observation")
                if observation.game_over:
                    raise ValueError("observation must be a live gameplay snapshot")
                if terminated != next_observation.game_over:
                    raise ValueError("terminated must match next_observation.game_over")
                if frames == 0 and not terminated:
                    raise ValueError("only a terminal transition may have zero frames")

                if previous_episode is None or episode != previous_episode:
                    if index != 0:
                        raise ValueError("every episode must begin at step 0")
                    if previous_episode is not None:
                        if episode != previous_episode + 1:
                            raise ValueError("episode numbers must be consecutive")
                        if pending is None or not pending.terminated:
                            raise ValueError("a new episode requires a terminal previous episode")
                    frames_since_bomb = None
                    previous_movement = None
                    movement_age = 0
                    episode_frames = 0
                    episodes += 1
                else:
                    if pending is not None and pending.terminated:
                        raise ValueError("a terminal episode cannot contain further steps")
                    if index != previous_index + 1:
                        raise ValueError("step numbers must be consecutive")
                    if observation != previous_next:
                        raise ValueError("observation does not match the previous next_observation")

                features = np.asarray(
                    encoder.encode(
                        Observation(snapshot=observation),
                        frames_since_bomb=frames_since_bomb,
                        previous_movement=previous_movement,
                        frames_since_movement_change=movement_age,
                    ),
                    dtype=np.float32,
                )
                if not bool(np.isfinite(features).all()):
                    raise ValueError("encoded features contain non-finite values")
                features.flags.writeable = False
                episode_frames += frames
                sample = DaggerSample(
                    features=features,
                    teacher_action=action,
                    teacher_safe_movements=tuple(
                        movement == action.movement for movement in range(movement_choices)
                    ),
                    learner_action=action,
                    executed_action=action,
                    used_teacher=True,
                    reward=reward,
                    frames=frames,
                    episode_frames=episode_frames,
                    terminated=terminated,
                    truncated=False,
                )
                # Match MemoryGymEnv: an unavailable request does not restart
                # cooldown, and a successful request occurs on the first frame.
                if action.bomb and bomb_is_available(observation.power, frames_since_bomb):
                    frames_since_bomb = max(0, frames - 1)
                elif frames_since_bomb is not None:
                    frames_since_bomb += frames
                if action.movement == previous_movement:
                    movement_age += frames
                else:
                    previous_movement = action.movement
                    movement_age = frames
                if pending is not None:
                    buffer.extend((pending,))
                pending = sample
                previous_episode = episode
                previous_index = index
                previous_next = next_observation
                transitions += 1
                completed += int(terminated)
                total_frames += frames
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error

    if pending is None:
        raise ValueError(f"{path}: no demonstration transitions")
    incomplete = () if pending.terminated else (previous_episode,)
    buffer.extend((replace(pending, truncated=not pending.terminated),))
    return DemonstrationSourceSummary(
        path=path,
        transitions=transitions,
        retained_samples=min(transitions, buffer.capacity),
        episodes=episodes,
        completed_episodes=completed,
        incomplete_episodes=incomplete,
        frames=total_frames,
    )


def _snapshot(value: object, name: str) -> Snapshot:
    data = _object(value, _SNAPSHOT_FIELDS, name)
    lives = _integer(data["lives"], f"{name}.lives", minimum=-1)
    game_over = _boolean(data["game_over"], f"{name}.game_over")
    # The native snapshot contract derives this flag from lives == -1.
    if game_over != (lives == -1):
        raise ValueError(f"{name}.game_over disagrees with lives")
    return Snapshot(
        player=Point(**_coordinates(data["player"], _POINT_FIELDS, f"{name}.player")),
        score=_integer(data["score"], f"{name}.score", minimum=0),
        power=_integer(data["power"], f"{name}.power", minimum=0),
        lives=lives,
        game_over=game_over,
        enemies=tuple(
            Rect(**_coordinates(item, _RECT_FIELDS, f"{name}.enemies[{index}]"))
            for index, item in enumerate(_array(data["enemies"], f"{name}.enemies"))
        ),
        enemy_bullets=tuple(
            EnemyBullet(**_coordinates(
                item, _RECT_FIELDS | {"dx", "dy"}, f"{name}.enemy_bullets[{index}]"
            ))
            for index, item in enumerate(_array(data["enemy_bullets"], f"{name}.enemy_bullets"))
        ),
        enemy_lasers=tuple(
            EnemyLaser(**_coordinates(
                item, _RECT_FIELDS | {"radian"}, f"{name}.enemy_lasers[{index}]"
            ))
            for index, item in enumerate(_array(data["enemy_lasers"], f"{name}.enemy_lasers"))
        ),
        resources=tuple(
            Point(**_coordinates(item, _POINT_FIELDS, f"{name}.resources[{index}]"))
            for index, item in enumerate(_array(data["resources"], f"{name}.resources"))
        ),
    )


def _coordinates(value: object, fields: frozenset[str], name: str) -> dict[str, float]:
    data = _object(value, fields, name)
    result = {field: _number(data[field], f"{name}.{field}") for field in fields}
    for dimension in ("width", "height"):
        if dimension in result and result[dimension] < 0.0:
            raise ValueError(f"{name}.{dimension} must not be negative")
    return result


def _object(value: object, fields: frozenset[str], name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    missing = fields - value.keys()
    extra = value.keys() - fields
    if missing or extra:
        raise ValueError(
            f"{name} fields: missing {sorted(missing)}, unexpected {sorted(extra)}"
        )
    return value


def _array(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _integer(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    checked = float(value)
    if not math.isfinite(checked):
        raise ValueError(f"{name} must be a finite number")
    return checked


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> float:
    raise ValueError(f"non-finite JSON number {value!r}")
