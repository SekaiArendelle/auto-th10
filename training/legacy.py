"""Auditable import of sparse 2024 scene captures, independent of the game API.

Run ``python -m training.legacy --source PATH --out runs/legacy/trajectory.jsonl``.
PATH is a label directory, its parent containing ``label``, or a dataset root
containing ``thdataset/label``. Only the label directory is enumerated/read.
Names must be ``<prefix>_<nonnegative ID>.json`` or ``<ID>.json`` with a single
prefix per trajectory. IDs determine order; they are not game frame numbers.

Schema ``auto_th10.legacy_trajectory`` version 1 preserves the complete source
JSON under ``observed``. It never fills absent gameplay fields, caps entities,
estimates entity velocities, or produces action/bomb labels. The optional weak
waypoint annotation describes displacement between usable neighbouring captures;
it cannot label the model's 17 movement choices or recover held keys.

``estimated_time_s`` is the source file's Unix mtime in seconds, a wall-clock
estimate, NOT game time. Invalid/nonpositive mtimes and nonincreasing clocks
break usable intervals; they are never repaired from IDs or an assumed FPS.
Positive intervals are retained even at gaps, with explicit continuity flags.
Teleport distance and maximum wall-clock interval are configurable heuristics in
source coordinate units/seconds, not evidence of death, bombs, pause or menus.
Exact repeats mean equal complete JSON scenes (including unknown fields and list
order), not a stationary player. Only a contiguous repeated suffix is trimmed,
keeping its first capture. Raw snapshots, hashes and metadata remain available
through ``LegacyTrajectory.snapshots`` for audit and statistics. Each label's
bytes and mtime come from one file handle; detectable concurrent source changes
are rejected before export.

All value objects, including nested observed JSON, are immutable. ``to_row``
restores JSON arrays/objects. ``summarize_legacy_trajectory`` bounds diagnostic
lists by default; ``--summary`` writes the complete summary to a new file while
stdout remains one bounded JSON object. Both destinations refuse overwriting.
"""

import argparse
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from types import MappingProxyType

SCHEMA_NAME = "auto_th10.legacy_trajectory"
SCHEMA_VERSION = 1
TIME_BASIS = "filesystem_mtime_wall_clock_estimate"
ENTITY_WIDTHS = MappingProxyType({
    "enemies": 4,
    "enemy_bullets": 4,
    "enemy_laser": 5,
    "resources": 2,
})
# These are explicit hypothetical budgets, not an encoder or an export limit.
REFERENCE_CAPACITIES = MappingProxyType({
    "enemies": 16,
    "enemy_bullets": 64,
    "enemy_laser": 8,
    "resources": 16,
})
_FILENAME = re.compile(r"(?:(?P<prefix>[A-Za-z][A-Za-z0-9_-]*)_)?(?P<id>[0-9]+)\.json", re.IGNORECASE)


class LegacyValidationError(ValueError):
    """The source cannot be imported without silently changing its meaning."""


@dataclass(frozen=True, slots=True)
class LegacySnapshot:
    source_id: int
    source_file: str
    source_sha256: str
    scene_sha256: str
    observed: Mapping[str, object]
    estimated_time_s: float | None
    source_mtime_ns: int | None
    clock_issue: str | None

    @property
    def player(self) -> tuple[float, float]:
        x, y = self.observed["player"]
        return float(x), float(y)


@dataclass(frozen=True, slots=True)
class LegacySample:
    sample_id: int
    snapshot: LegacySnapshot
    next_source_id: int | None
    next_player: tuple[float, float] | None
    elapsed_s: float | None
    wall_clock_delta_s: float | None
    missing_ids: tuple[int, int] | None
    teleport_suspected: bool
    repeated_scene: bool
    break_reasons: tuple[str, ...]
    delta_player: tuple[float, float] | None

    @property
    def usable(self) -> bool:
        """A conservative weak waypoint edge, never a verified game transition."""
        return self.next_source_id is not None and not self.break_reasons


@dataclass(frozen=True, slots=True)
class LegacySpan:
    start_source_id: int
    end_source_id: int
    sample_count: int
    estimated_duration_s: float | None


@dataclass(frozen=True, slots=True)
class LegacyTrajectory:
    source: Path
    snapshots: tuple[LegacySnapshot, ...]
    samples: tuple[LegacySample, ...]
    continuous_intervals: tuple[LegacySpan, ...]
    frozen_segments: tuple[LegacySpan, ...]
    filtered_tail_samples: int
    teleport_distance: float
    max_interval_s: float
    trim_frozen_tail: bool


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


def _validate_finite(value: object, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise LegacyValidationError(f"{location}: expected a finite number")
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite(item, f"{location}[{index}]")


def _validate_vector(value: object, width: int, location: str) -> None:
    if not isinstance(value, list) or len(value) != width:
        raise LegacyValidationError(f"{location}: expected an array of {width} numbers")
    for index, item in enumerate(value):
        try:
            finite = type(item) in (int, float) and math.isfinite(item)
        except OverflowError:
            finite = False
        if not finite:
            raise LegacyValidationError(f"{location}[{index}]: expected a finite number (not bool)")
    if width >= 4 and (value[2] < 0 or value[3] < 0):
        raise LegacyValidationError(f"{location}: width and height must be nonnegative")


def _validate_scene(value: object, path: Path) -> dict[str, object]:
    location = str(path)
    if not isinstance(value, dict):
        raise LegacyValidationError(f"{location}: expected a JSON object")
    _validate_finite(value, location)
    for key in ("player", *ENTITY_WIDTHS):
        if key not in value:
            raise LegacyValidationError(f"{location}: missing required scene field {key!r}")
    _validate_vector(value["player"], 2, f"{location}.player")
    for key, width in ENTITY_WIDTHS.items():
        entities = value[key]
        if not isinstance(entities, list):
            raise LegacyValidationError(f"{location}.{key}: expected an array of entities")
        for index, entity in enumerate(entities):
            _validate_vector(entity, width, f"{location}.{key}[{index}]")
    return value


def _positive_finite(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _file_identity(stat: os.stat_result) -> tuple[int, int] | None:
    # An unavailable inode is not enough evidence to delete a path during rollback.
    return (stat.st_dev, stat.st_ino) if stat.st_ino else None


def _source_signature(stat: os.stat_result) -> tuple[object, ...]:
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _read_snapshot(path: Path, source_id: int) -> LegacySnapshot:
    try:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            raw = stream.read()
            stat = os.fstat(stream.fileno())
            current = path.stat()
            if (
                _source_signature(before) != _source_signature(stat)
                or before.st_ctime_ns != stat.st_ctime_ns
                # Windows path stat and handle fstat can disagree on creation time.
                or _source_signature(stat) != _source_signature(current)
                or stat.st_size != len(raw)
            ):
                raise LegacyValidationError("source changed while reading; retry with stable labels")
        value = json.loads(
            raw.decode("utf-8-sig"), object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError, RecursionError) as error:
        raise LegacyValidationError(f"{path}: cannot read scene: {error}") from error
    try:
        observed = _freeze(_validate_scene(value, path))
    except RecursionError as error:
        raise LegacyValidationError(f"{path}: JSON nesting is too deep") from error
    mtime = stat.st_mtime
    mtime_ns = stat.st_mtime_ns
    valid_clock = (
        _positive_finite(mtime) and type(mtime_ns) is int and _positive_finite(mtime_ns)
        and math.isclose(mtime, mtime_ns / 1_000_000_000, rel_tol=1e-15, abs_tol=1e-6)
    )
    clock_issue = None if valid_clock else f"invalid_mtime: seconds={mtime!r}, ns={mtime_ns!r}"
    # Canonical JSON keeps true distinct from 1 (Python container equality does not).
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    scene_sha256 = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    return LegacySnapshot(
        source_id, path.name, hashlib.sha256(raw).hexdigest(), scene_sha256, observed,
        float(mtime) if valid_clock else None,
        mtime_ns if valid_clock else None, clock_issue,
    )


def _label_directory(source: Path) -> Path:
    source = source.resolve()
    for candidate in (source / "label", source / "thdataset" / "label", source):
        if candidate.is_dir():
            return candidate.resolve()
    raise LegacyValidationError(f"{source}: expected an existing label directory or dataset root")


def _source_files(source: Path) -> list[tuple[int, Path]]:
    files: dict[int, Path] = {}
    prefixes: set[str] = set()
    for path in sorted(source.iterdir()):
        match = _FILENAME.fullmatch(path.name)
        if match is None or not path.is_file():
            raise LegacyValidationError(
                f"{path}: malformed label name or non-file; expected <prefix>_<ID>.json or <ID>.json"
            )
        try:
            source_id = int(match["id"])
        except ValueError as error:
            raise LegacyValidationError(f"{path}: invalid numeric source ID") from error
        if source_id in files:
            raise LegacyValidationError(
                f"{path}: duplicate source ID {source_id}; also in {files[source_id]}"
            )
        files[source_id] = path
        prefixes.add(match["prefix"] or "")
    if not files:
        raise LegacyValidationError(f"{source}: no label JSON files")
    if len(prefixes) != 1:
        raise LegacyValidationError(f"{source}: mixed filename prefixes; expected one trajectory")
    return sorted(files.items())


def _wall_clock_delta(left: LegacySnapshot, right: LegacySnapshot) -> float | None:
    if left.source_mtime_ns is None or right.source_mtime_ns is None:
        return None
    # Subtract integers first: Unix seconds as floats can erase small intervals.
    return (right.source_mtime_ns - left.source_mtime_ns) / 1_000_000_000


def _duration(snapshots: Sequence[LegacySnapshot]) -> float | None:
    deltas = [_wall_clock_delta(left, right) for left, right in zip(snapshots, snapshots[1:])]
    if any(snapshot.source_mtime_ns is None for snapshot in snapshots):
        return None
    if any(delta <= 0 for delta in deltas):
        return None
    return _wall_clock_delta(snapshots[0], snapshots[-1])


def _span(snapshots: Sequence[LegacySnapshot]) -> LegacySpan:
    return LegacySpan(
        snapshots[0].source_id, snapshots[-1].source_id,
        len(snapshots), _duration(snapshots),
    )


def _frozen_spans(snapshots: tuple[LegacySnapshot, ...]) -> tuple[LegacySpan, ...]:
    spans: list[LegacySpan] = []
    start = 0
    for index in range(1, len(snapshots) + 1):
        if index < len(snapshots):
            previous, current = snapshots[index - 1:index + 1]
            if current.source_id == previous.source_id + 1 and current.scene_sha256 == previous.scene_sha256:
                continue
        if index - start >= 2:
            spans.append(_span(snapshots[start:index]))
        start = index
    return tuple(spans)


def _make_sample(
    index: int, snapshot: LegacySnapshot, following: LegacySnapshot | None,
    teleport_distance: float, max_interval_s: float, trimmed: bool,
) -> LegacySample:
    if following is None:
        reason = "trimmed_frozen_tail" if trimmed else "end_of_source"
        return LegacySample(index, snapshot, None, None, None, None, None, False, False, (reason,), None)
    reasons: list[str] = []
    missing_ids = None
    if following.source_id != snapshot.source_id + 1:
        missing_ids = (snapshot.source_id + 1, following.source_id - 1)
        reasons.append("missing_ids")
    delta_s = _wall_clock_delta(snapshot, following)
    if delta_s is None:
        reasons.append("invalid_mtime")
    else:
        if delta_s <= 0:
            reasons.append("nonpositive_mtime_delta")
        elif delta_s > max_interval_s:
            reasons.append("long_wall_clock_interval")
    delta_player = tuple(b - a for a, b in zip(snapshot.player, following.player))
    if not all(math.isfinite(value) for value in (*delta_player, math.hypot(*delta_player))):
        raise LegacyValidationError(
            f"{snapshot.source_file} -> {following.source_file}: player displacement is not finite"
        )
    teleport = math.hypot(*delta_player) > teleport_distance
    repeated = snapshot.scene_sha256 == following.scene_sha256
    if teleport:
        reasons.append("teleport_suspected")
    if repeated:
        reasons.append("repeated_scene")
    return LegacySample(
        index, snapshot, following.source_id, following.player,
        delta_s if delta_s is not None and delta_s > 0 else None,
        delta_s, missing_ids, teleport, repeated, tuple(reasons), delta_player,
    )


def load_legacy_trajectory(
    source: Path, *, trim_frozen_tail: bool = True,
    teleport_distance: float = 100.0, max_interval_s: float = 1.0,
) -> LegacyTrajectory:
    """Validate every label before producing immutable, numerically ordered samples.

    ``snapshots`` includes the unmodified suffix; ``samples`` is the exported
    view. A usable interval has at least two captures linked by consecutive IDs,
    positive bounded mtime deltas, no suspected teleport and no repeated scene.
    This conservative filter is for weak trajectory supervision, not proof that
    any edge is continuous gameplay. No image or game modules are imported.
    """
    for name, value in (("teleport_distance", teleport_distance), ("max_interval_s", max_interval_s)):
        if not _positive_finite(value):
            raise ValueError(f"{name} must be a positive finite number")
    if type(trim_frozen_tail) is not bool:
        raise TypeError("trim_frozen_tail must be bool")
    directory = _label_directory(source)
    snapshots = tuple(_read_snapshot(path, source_id) for source_id, path in _source_files(directory))
    frozen_segments = _frozen_spans(snapshots)
    filtered = 0
    if trim_frozen_tail and frozen_segments and frozen_segments[-1].end_source_id == snapshots[-1].source_id:
        filtered = frozen_segments[-1].sample_count - 1
    retained = snapshots[:len(snapshots) - filtered]
    samples = tuple(
        _make_sample(
            index, snapshot, retained[index + 1] if index + 1 < len(retained) else None,
            teleport_distance, max_interval_s, bool(filtered),
        )
        for index, snapshot in enumerate(retained)
    )
    intervals: list[LegacySpan] = []
    start = 0
    for index, sample in enumerate(samples):
        if not sample.usable:
            if index > start:
                intervals.append(_span(retained[start:index + 1]))
            start = index + 1
    return LegacyTrajectory(
        directory, snapshots, samples, tuple(intervals), frozen_segments,
        filtered, float(teleport_distance), float(max_interval_s), trim_frozen_tail,
    )


def to_row(sample: LegacySample) -> dict[str, object]:
    """Serialize a standalone versioned row without inventing gameplay fields."""
    snapshot = sample.snapshot
    missing = sample.missing_ids
    annotation = None
    if sample.usable:
        annotation = {
            "kind": "player_waypoint", "supervision": "weak", "is_action_label": False,
            "units": "source_coordinates", "delta_player": list(sample.delta_player),
            "target_player": list(sample.next_player),
        }
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample.sample_id,
        "source_id": snapshot.source_id,
        "source_file": snapshot.source_file,
        "source_sha256": snapshot.source_sha256,
        "scene_sha256": snapshot.scene_sha256,
        "time_basis": TIME_BASIS,
        "source_mtime_ns": snapshot.source_mtime_ns,
        "estimated_time_s": snapshot.estimated_time_s,
        "clock_issue": snapshot.clock_issue,
        "observed": _thaw(snapshot.observed),
        "next_source_id": sample.next_source_id,
        "next_player": list(sample.next_player) if sample.next_player is not None else None,
        "elapsed_s": sample.elapsed_s,
        "continuity": {
            "usable_for_weak_waypoint": sample.usable,
            "break_reasons": list(sample.break_reasons),
            "missing_ids": [] if missing is None else [{
                "start": missing[0], "end": missing[1], "count": missing[1] - missing[0] + 1,
            }],
            "wall_clock_delta_s": sample.wall_clock_delta_s,
            "teleport_suspected": sample.teleport_suspected,
            "repeated_scene": sample.repeated_scene,
        },
        "weak_annotation": annotation,
    }


def _bounded(items: Sequence[object], limit: int | None) -> dict[str, object]:
    shown = items if limit is None else items[:limit]
    return {"count": len(items), "items": list(shown), "omitted": len(items) - len(shown)}


def summarize_legacy_trajectory(
    trajectory: LegacyTrajectory, *, detail_limit: int | None = 20,
) -> dict[str, object]:
    """Report raw density and retained coverage; hypothetical caps never drop data.

    Diagnostic lists are bounded, counts/statistics always cover all snapshots.
    Pass ``detail_limit=None`` for an unabridged machine-readable report.
    """
    if detail_limit is not None and (type(detail_limit) is not int or detail_limit < 0):
        raise ValueError("detail_limit must be a nonnegative integer or None")
    raw = trajectory.snapshots
    retained = tuple(sample.snapshot for sample in trajectory.samples)
    missing = [
        {"start": left.source_id + 1, "end": right.source_id - 1,
         "count": right.source_id - left.source_id - 1}
        for left, right in zip(raw, raw[1:]) if right.source_id > left.source_id + 1
    ]
    entity_stats: dict[str, object] = {}
    for key, capacity in REFERENCE_CAPACITIES.items():
        counts = sorted(len(snapshot.observed[key]) for snapshot in raw)
        total = sum(counts)
        tail_entities = sum(len(snapshot.observed[key]) for snapshot in raw[len(retained):])
        dropped = sum(max(0, count - capacity) for count in counts)
        over = sum(count > capacity for count in counts)
        entity_stats[key] = {
            "total": total, "mean": total / len(raw), "max": counts[-1],
            "p50": median(counts), "p95": counts[math.ceil(len(counts) * 0.95) - 1],
            "reference_capacity": capacity, "over_capacity_samples": over,
            "over_capacity_sample_fraction": over / len(raw),
            "reference_dropped_entities": dropped,
            "reference_truncation_fraction": dropped / total if total else 0.0,
            "exported_entities": total - tail_entities, "tail_filtered_entities": tail_entities,
            "export_entity_cap": None,
            "export_cap_dropped_entities": 0, "export_cap_truncation_fraction": 0.0,
        }
    deltas = [
        delta for left, right in zip(raw, raw[1:])
        if (delta := _wall_clock_delta(left, right)) is not None
    ]
    positive = [delta for delta in deltas if delta > 0]
    teleports = [
        {"source_id": sample.snapshot.source_id, "next_source_id": sample.next_source_id,
         "distance": math.hypot(*sample.delta_player)}
        for sample in trajectory.samples if sample.teleport_suspected
    ]
    return {
        "schema": "auto_th10.legacy_summary", "schema_version": SCHEMA_VERSION,
        "source_directory": str(trajectory.source),
        "raw_samples": len(raw), "exported_samples": len(retained),
        "source_id_range": [raw[0].source_id, raw[-1].source_id],
        "missing_id_count": sum(gap["count"] for gap in missing),
        "missing_ids": _bounded(missing, detail_limit),
        "filtered_tail_samples": trajectory.filtered_tail_samples,
        "continuous_intervals": _bounded([asdict(span) for span in trajectory.continuous_intervals], detail_limit),
        "usable_transition_count": sum(sample.usable for sample in trajectory.samples),
        "usable_estimated_duration_s": sum(span.estimated_duration_s for span in trajectory.continuous_intervals),
        "frozen_segments": _bounded([asdict(span) for span in trajectory.frozen_segments], detail_limit),
        "teleports_suspected": _bounded(teleports, detail_limit),
        "clock": {
            "basis": TIME_BASIS, "is_game_time": False,
            "raw_estimated_duration_s": _duration(raw),
            "exported_estimated_duration_s": _duration(retained),
            "invalid_mtime_samples": sum(snapshot.clock_issue is not None for snapshot in raw),
            "nonpositive_intervals": sum(delta <= 0 for delta in deltas),
            "long_intervals": sum(delta > trajectory.max_interval_s for delta in deltas),
            "positive_interval_s": {
                "min": min(positive) if positive else None,
                "median": median(positive) if positive else None,
                "max": max(positive) if positive else None,
            },
        },
        "heuristics": {
            "teleport_distance_source_units": trajectory.teleport_distance,
            "max_wall_clock_interval_s": trajectory.max_interval_s,
            "trim_frozen_tail": trajectory.trim_frozen_tail,
            "repeat_basis": "equal_canonical_JSON_including_unknowns_and_consecutive_IDs",
            "usable_intervals_are_verified_gameplay": False,
        },
        "entity_statistics_basis": "all_raw_snapshots; reference_caps_are_hypothetical; retained_entity_lists_are_lossless",
        "entities": entity_stats,
        "supervision": "weak_player_waypoints_only; no_action_bomb_velocity_or_game_frame_inference",
    }


def write_legacy_trajectory(
    trajectory: LegacyTrajectory, output: Path, *, summary_path: Path | None = None,
) -> dict[str, object]:
    """Write exclusively; clean identifiable partials and report cleanup failures."""
    destinations = [output] if summary_path is None else [output, summary_path]
    resolved = [path.resolve() for path in destinations]
    if len(set(resolved)) != len(resolved):
        raise ValueError("trajectory and summary destinations must be different")
    for path, target in zip(destinations, resolved):
        if target.is_relative_to(trajectory.source):
            raise ValueError(f"{path}: output must be outside the source label directory")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path}: refusing to overwrite existing output")
    summary = summarize_legacy_trajectory(trajectory)
    created: list[tuple[Path, tuple[int, int] | None]] = []
    try:
        with ExitStack() as stack:
            streams = []
            for path in destinations:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
                streams.append(stream)
                created.append((path, None))
                created[-1] = (path, _file_identity(os.fstat(stream.fileno())))
            for sample in trajectory.samples:
                streams[0].write(json.dumps(to_row(sample), allow_nan=False) + "\n")
            if summary_path is not None:
                json.dump(
                    summarize_legacy_trajectory(trajectory, detail_limit=None), streams[1],
                    allow_nan=False, indent=2,
                )
                streams[1].write("\n")
    except BaseException as error:
        for path, identity in created:
            try:
                if identity is None or _file_identity(path.lstat()) != identity:
                    error.add_note(f"{path}: partial output retained; file ownership cannot be confirmed")
                    continue
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                error.add_note(f"{path}: partial output cleanup failed: {cleanup_error}")
        raise
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.legacy",
        description="Import sparse legacy scene JSON; mtimes are wall-clock estimates, never game frames/actions.",
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/legacy/trajectory.jsonl"))
    parser.add_argument("--summary", type=Path, help="write the complete summary to a new JSON file")
    parser.add_argument("--keep-frozen-tail", action="store_true", help="retain exact repeated trailing scenes")
    parser.add_argument("--teleport-distance", type=float, default=100.0, help="heuristic jump distance in source units")
    parser.add_argument("--max-interval-s", type=float, default=1.0, help="heuristic maximum usable wall-clock gap")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        trajectory = load_legacy_trajectory(
            args.source, trim_frozen_tail=not args.keep_frozen_tail,
            teleport_distance=args.teleport_distance, max_interval_s=args.max_interval_s,
        )
        summary = write_legacy_trajectory(trajectory, args.out, summary_path=args.summary)
    except (OSError, ValueError, TypeError) as error:
        parser.error("\n".join((str(error), *getattr(error, "__notes__", ()))))
    print(json.dumps(summary, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
