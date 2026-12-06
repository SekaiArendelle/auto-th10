"""Teacher-first handoff driven by recent, pre-update rollout validation.

The controller never reads training-batch metrics. ``consume`` uses the learner
choices already recorded beside teacher labels, even while beta is one. Danger
and bomb recall are independent validation slices: a dangerous bomb row belongs
to both denominators, but receives no duplicated sampling or loss weight here.
"""

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from numbers import Real

from .actions import ActionSpec
from .dagger import DaggerRollout


def _require_count(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_fraction(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return float(value)


@dataclass(frozen=True, slots=True)
class CurriculumSpec:
    """Explicit gates; smaller smoke-run limits must be selected by the caller.

    Safe accuracy is measured only where fewer than 17 movements are safe.
    Preferred accuracy uses all validation rows; bomb recall uses only positive
    teacher labels. The window counts rollouts, allowing rare bombs to accumulate
    over several rounds without retaining evidence indefinitely.
    """

    warmup_episodes: int = 1
    warmup_samples: int = 60_000
    preferred_accuracy: float = 0.8
    safe_accuracy: float = 0.95
    bomb_recall: float = 0.9
    min_validation_samples: int = 2_048
    min_danger_samples: int = 128
    min_bomb_positives: int = 20
    validation_window: int = 5
    required_passes: int = 3
    beta_decay: float = 0.9
    beta_min: float = 0.05

    def __post_init__(self) -> None:
        for name in ("warmup_episodes", "warmup_samples"):
            _require_count(getattr(self, name), name)
        for name in (
            "min_validation_samples",
            "min_danger_samples",
            "min_bomb_positives",
            "validation_window",
            "required_passes",
        ):
            _require_count(getattr(self, name), name, minimum=1)
        for name in (
            "preferred_accuracy", "safe_accuracy", "bomb_recall", "beta_decay", "beta_min"
        ):
            object.__setattr__(self, name, _require_fraction(getattr(self, name), name))
        if not 0.0 < self.beta_decay < 1.0:
            raise ValueError("beta_decay must be in (0, 1)")
        if self.beta_min <= 0.0:
            raise ValueError("beta_min must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class _ValidationCounts:
    samples: int = 0
    preferred_correct: int = 0
    danger_samples: int = 0
    safe_correct: int = 0
    bomb_positives: int = 0
    bomb_true_positives: int = 0
    bomb_predictions: int = 0

    @classmethod
    def from_state_dict(cls, state: object) -> _ValidationCounts:
        _require_keys(state, {field.name for field in fields(cls)}, "validation")
        for name, value in state.items():
            _require_count(value, f"validation {name}")
        counts = cls(**state)
        if (
            counts.samples < 1
            or counts.preferred_correct > counts.samples
            or counts.danger_samples > counts.samples
            or counts.safe_correct > counts.danger_samples
            or counts.preferred_correct
            > counts.samples - counts.danger_samples + counts.safe_correct
            or counts.bomb_positives > counts.samples
            or counts.bomb_predictions > counts.samples
            or counts.bomb_true_positives > counts.bomb_positives
            or counts.bomb_true_positives > counts.bomb_predictions
            or counts.bomb_positives + counts.bomb_predictions
            - counts.bomb_true_positives > counts.samples
        ):
            raise ValueError("inconsistent curriculum validation counts")
        return counts


class TeacherCurriculum:
    """Keep pure-teacher warmup, then decay beta only after validated passes.

    Call ``consume(result.rollout)`` once per completed DAgger transaction and
    use ``beta`` for the next rollout. Full warmup episodes must start at episode
    frame zero, execute only teacher actions, and terminate naturally. Partial
    episodes and Gym truncations do not count. Failed gates hold beta and reset
    the pass streak. Every decay clears the validation window and streak, so a
    fresh gate at beta_min is required before ``ready_for_ppo`` becomes true.
    """

    def __init__(self, spec: CurriculumSpec = CurriculumSpec()) -> None:
        if not isinstance(spec, CurriculumSpec):
            raise TypeError("spec must be a CurriculumSpec")
        self._spec = spec
        self._beta = 1.0
        self._warmup_teacher_samples = 0
        self._warmup_episodes = 0
        self._episode_teacher_only: bool | None = None
        self._episode_frames = 0
        self._validation: deque[_ValidationCounts] = deque(
            maxlen=spec.validation_window
        )
        self._pass_streak = 0

    @property
    def spec(self) -> CurriculumSpec:
        return self._spec

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def warmup_teacher_samples(self) -> int:
        return self._warmup_teacher_samples

    @property
    def warmup_episodes(self) -> int:
        return self._warmup_episodes

    @property
    def warmup_complete(self) -> bool:
        return (
            self._warmup_teacher_samples >= self.spec.warmup_samples
            and self._warmup_episodes >= self.spec.warmup_episodes
        )

    @property
    def pass_streak(self) -> int:
        return self._pass_streak

    @property
    def validation(self) -> dict[str, int | float | None]:
        """Recent counts and rates; missing evidence produces ``None`` rates."""
        counts = self._validation_counts()
        return {
            **asdict(counts),
            "preferred_accuracy": _rate(counts.preferred_correct, counts.samples),
            "safe_accuracy": _rate(counts.safe_correct, counts.danger_samples),
            "bomb_recall": _rate(
                counts.bomb_true_positives, counts.bomb_positives
            ),
            "bomb_precision": _rate(
                counts.bomb_true_positives, counts.bomb_predictions
            ),
        }

    @property
    def ready_for_ppo(self) -> bool:
        return (
            self.warmup_complete
            and self.beta <= self.spec.beta_min
            and self.pass_streak >= self.spec.required_passes
            and self._passes(self._validation_counts())
        )

    def consume(self, rollout: DaggerRollout) -> None:
        """Validate recorded learner actions without consulting the updated model."""
        counts = _count_rollout(rollout)
        if not self.warmup_complete:
            self._consume_warmup(rollout)
        self._validation.append(counts)
        if not self.warmup_complete:
            self._pass_streak = 0
            return
        if not self._passes(self._validation_counts()):
            self._pass_streak = 0
            return
        self._pass_streak = min(self.spec.required_passes, self._pass_streak + 1)
        if (
            self.pass_streak >= self.spec.required_passes
            and self.beta > self.spec.beta_min
        ):
            self._beta = max(self.spec.beta_min, self.beta * self.spec.beta_decay)
            self._validation.clear()
            self._pass_streak = 0

    def state_dict(self) -> dict[str, object]:
        """Return plain Python state suitable for JSON or weights-only checkpoints."""
        return {
            "version": 1,
            "spec": asdict(self.spec),
            "beta": self.beta,
            "warmup_teacher_samples": self.warmup_teacher_samples,
            "warmup_episodes": self.warmup_episodes,
            "episode_teacher_only": self._episode_teacher_only,
            "episode_frames": self._episode_frames,
            "validation": [asdict(counts) for counts in self._validation],
            "pass_streak": self.pass_streak,
        }

    @classmethod
    def from_state_dict(cls, state: object) -> TeacherCurriculum:
        """Restore all gates, rejecting missing, extra and inconsistent state."""
        _require_keys(
            state,
            {
                "version",
                "spec",
                "beta",
                "warmup_teacher_samples",
                "warmup_episodes",
                "episode_teacher_only",
                "episode_frames",
                "validation",
                "pass_streak",
            },
            "state",
        )
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("unsupported curriculum state version")
        spec_state = state["spec"]
        _require_keys(
            spec_state, {field.name for field in fields(CurriculumSpec)}, "spec"
        )
        controller = cls(CurriculumSpec(**spec_state))
        beta = _require_fraction(state["beta"], "beta")
        if beta < controller.spec.beta_min:
            raise ValueError("curriculum beta is below beta_min")
        controller._beta = beta
        controller._warmup_teacher_samples = _require_count(
            state["warmup_teacher_samples"], "warmup_teacher_samples"
        )
        controller._warmup_episodes = _require_count(
            state["warmup_episodes"], "warmup_episodes"
        )
        if controller.warmup_episodes > controller.warmup_teacher_samples:
            raise ValueError("warmup episodes exceed teacher samples")
        episode_teacher_only = state["episode_teacher_only"]
        if episode_teacher_only is not None and type(episode_teacher_only) is not bool:
            raise ValueError("episode_teacher_only must be boolean or None")
        controller._episode_teacher_only = episode_teacher_only
        controller._episode_frames = _require_count(
            state["episode_frames"], "episode_frames"
        )
        if episode_teacher_only is None and controller._episode_frames:
            raise ValueError("inactive warmup episode has a frame count")
        if controller.warmup_complete and episode_teacher_only is not None:
            raise ValueError("completed warmup retains an active episode")
        validation = state["validation"]
        if (
            not isinstance(validation, list)
            or len(validation) > controller.spec.validation_window
        ):
            raise ValueError("invalid curriculum validation window")
        controller._validation.extend(
            _ValidationCounts.from_state_dict(entry) for entry in validation
        )
        controller._pass_streak = _require_count(state["pass_streak"], "pass_streak")
        if controller.pass_streak > controller.spec.required_passes:
            raise ValueError("curriculum pass_streak exceeds required_passes")
        if not controller.warmup_complete and (beta != 1.0 or controller.pass_streak):
            raise ValueError("unfinished warmup must retain beta one and no passes")
        if controller.pass_streak and not controller._passes(
            controller._validation_counts()
        ):
            raise ValueError("curriculum pass_streak lacks passing validation")
        if (
            controller.pass_streak == controller.spec.required_passes
            and beta > controller.spec.beta_min
        ):
            raise ValueError("passing curriculum state has not decayed beta")
        if len(controller._validation) < controller.spec.validation_window:
            entries = list(controller._validation)
            possible_passes = 0
            for end in range(1, len(entries) + 1):
                if controller._passes(_sum_counts(entries[:end])):
                    possible_passes += 1
                else:
                    possible_passes = 0
            if controller.pass_streak > possible_passes:
                raise ValueError("curriculum pass_streak exceeds validation history")
        return controller

    def _consume_warmup(self, rollout: DaggerRollout) -> None:
        for sample in rollout.samples:
            starts_episode = sample.episode_frames == sample.frames
            if self._episode_teacher_only is None or (
                starts_episode and self._episode_frames > 0
            ):
                self._episode_teacher_only = starts_episode
            elif sample.episode_frames - sample.frames != self._episode_frames:
                self._episode_teacher_only = False
            used_teacher = (
                sample.used_teacher and sample.executed_action == sample.teacher_action
            )
            self._warmup_teacher_samples += int(used_teacher)
            self._episode_teacher_only = self._episode_teacher_only and used_teacher
            self._episode_frames = sample.episode_frames
        if rollout.terminated or rollout.truncated:
            if (
                rollout.terminated
                and not rollout.truncated
                and self._episode_teacher_only
            ):
                self._warmup_episodes += 1
            self._episode_teacher_only = None
            self._episode_frames = 0
        else:
            self._episode_frames = (
                rollout.episode_frames
                if rollout.next_episode_frames is None
                else rollout.next_episode_frames
            )
        if self.warmup_complete:
            self._episode_teacher_only = None
            self._episode_frames = 0

    def _validation_counts(self) -> _ValidationCounts:
        return _sum_counts(self._validation)

    def _passes(self, counts: _ValidationCounts) -> bool:
        return (
            counts.samples >= self.spec.min_validation_samples
            and counts.danger_samples >= self.spec.min_danger_samples
            and counts.bomb_positives >= self.spec.min_bomb_positives
            and counts.preferred_correct / counts.samples >= self.spec.preferred_accuracy
            and counts.safe_correct / counts.danger_samples >= self.spec.safe_accuracy
            and counts.bomb_true_positives / counts.bomb_positives >= self.spec.bomb_recall
        )


def _count_rollout(rollout: DaggerRollout) -> _ValidationCounts:
    if not rollout.samples:
        raise ValueError("curriculum requires a nonempty rollout")
    movement_choices = ActionSpec().movement_choices
    preferred_correct = danger_samples = safe_correct = 0
    bomb_positives = bomb_true_positives = bomb_predictions = 0
    for sample in rollout.samples:
        safe = sample.teacher_safe_movements
        if (
            len(safe) != movement_choices
            or any(type(value) is not bool for value in safe)
            or not any(safe)
        ):
            raise ValueError("invalid curriculum teacher safe movements")
        for action in (sample.teacher_action, sample.learner_action):
            if (
                type(action.movement) is not int
                or not 0 <= action.movement < movement_choices
                or not isinstance(action.bomb, (bool, int))
                or action.bomb not in (0, 1)
            ):
                raise ValueError("invalid curriculum model action")
        if not safe[sample.teacher_action.movement]:
            raise ValueError("curriculum preferred teacher movement is not safe")
        frames = _require_count(sample.frames, "sample frames")
        if _require_count(sample.episode_frames, "sample episode_frames") < frames:
            raise ValueError("sample episode_frames is less than its frames")
        preferred_correct += (
            sample.learner_action.movement == sample.teacher_action.movement
        )
        if not all(safe):
            danger_samples += 1
            safe_correct += safe[sample.learner_action.movement]
        bomb_positives += bool(sample.teacher_action.bomb)
        bomb_predictions += bool(sample.learner_action.bomb)
        bomb_true_positives += bool(
            sample.teacher_action.bomb and sample.learner_action.bomb
        )
    if (
        _require_count(rollout.episode_frames, "rollout episode_frames")
        < rollout.samples[-1].episode_frames
    ):
        raise ValueError("rollout episode_frames precedes its final sample")
    if (
        rollout.next_episode_frames is not None
        and _require_count(rollout.next_episode_frames, "next_episode_frames")
        < rollout.episode_frames
    ):
        raise ValueError("next_episode_frames precedes its rollout")
    return _ValidationCounts(
        samples=len(rollout.samples),
        preferred_correct=preferred_correct,
        danger_samples=danger_samples,
        safe_correct=safe_correct,
        bomb_positives=bomb_positives,
        bomb_true_positives=bomb_true_positives,
        bomb_predictions=bomb_predictions,
    )


def _sum_counts(entries: Iterable[_ValidationCounts]) -> _ValidationCounts:
    counts = tuple(entries)
    return _ValidationCounts(
        **{
            field.name: sum(getattr(entry, field.name) for entry in counts)
            for field in fields(_ValidationCounts)
        }
    )


def _require_keys(state: object, expected: set[str], name: str) -> None:
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError(f"curriculum {name} has missing or unexpected fields")


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
