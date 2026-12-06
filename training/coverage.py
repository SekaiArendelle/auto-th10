"""Compare coarse observation coverage without constructing training features.

Run ``python -m training.coverage --legacy PATH [--demonstrations JSONL]
--out runs/coverage/report.json``. Legacy input uses its public trajectory loader
and retained sample view, including its frozen-tail and continuity decisions.
Demo datasets, JSONL and JSONL.gz are streamed: schema 2 and the common geometry are
validated, extra fields are allowed, and only ``observation`` is counted. This
is a geometry projection reader, not validation for supervised training.

The fixed 8 x 10 player grid uses the feature convention x=[-200, 200],
y=[0, 480]. Finite out-of-field players clamp to edge cells and are counted
separately. Grid cells are joint with bullet counts 0/1-16/17-64/65-128/>128.
Coverage is a sample-occupancy diagnostic, not a safety or policy-skill metric.
It never supplies gradients, labels, sampling weights, or a curriculum gate.
Unknown score/lives/power/velocity/action are neither filled nor used in bins.
"""

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

from .legacy import LegacyTrajectory, REFERENCE_CAPACITIES, load_legacy_trajectory

SCHEMA_NAME = "auto_th10.geometry_coverage"
SCHEMA_VERSION = 1
COUNT_BANDS = ("0", "1-16", "17-64", "65-128", ">128")
# Match legacy's public entity names; schema 2 spells lasers in the plural.
_DEMO_ENTITIES = {
    "enemies": ("enemies", ("x", "y", "width", "height")),
    "enemy_bullets": ("enemy_bullets", ("x", "y", "width", "height")),
    "enemy_laser": ("enemy_lasers", ("x", "y", "width", "height", "radian")),
    "resources": ("resources", ("x", "y")),
}
_UNUSED_FIELDS = ("score", "lives", "power", "action")
type GeometryBin = tuple[int, int, str]


def _count_band(count: int) -> str:
    for upper, band in zip((0, 16, 64, 128), COUNT_BANDS):
        if count <= upper:
            return band
    return COUNT_BANDS[-1]


def _bin_rows(bins: Mapping[GeometryBin, int]) -> list[dict[str, object]]:
    return [
        {"player_x_bin": x, "player_y_bin": y, "bullet_count_bin": band, "samples": count}
        for (x, y, band), count in sorted(bins.items())
    ]


class _Counts:
    def __init__(self) -> None:
        self.samples = 0
        self.bins: Counter[GeometryBin] = Counter()
        self.entities: dict[str, Counter[int]] = {key: Counter() for key in REFERENCE_CAPACITIES}
        self.out_of_field = 0
        self.missing_fields: Counter[str] = Counter(dict.fromkeys(_UNUSED_FIELDS, 0))
        self.missing_velocity_entities = 0

    def add(
        self, player: tuple[float, float], counts: Mapping[str, int], *,
        missing_fields: Iterable[str], missing_velocity_entities: int,
    ) -> None:
        x, y = player
        x_bin = min(7, int((min(200.0, max(-200.0, x)) + 200.0) / 50.0))
        y_bin = min(9, int(min(480.0, max(0.0, y)) / 48.0))
        self.bins[x_bin, y_bin, _count_band(counts["enemy_bullets"])] += 1
        self.out_of_field += int(not (-200.0 <= x <= 200.0 and 0.0 <= y <= 480.0))
        self.samples += 1
        self.missing_fields.update(missing_fields)
        self.missing_velocity_entities += missing_velocity_entities
        for key, count in counts.items():
            self.entities[key][count] += 1

    def summary(self) -> dict[str, object]:
        entities = {}
        for key, capacity in REFERENCE_CAPACITIES.items():
            counts = self.entities[key]
            total = sum(count * frequency for count, frequency in counts.items())
            over = sum(frequency for count, frequency in counts.items() if count > capacity)
            excess = sum(max(0, count - capacity) * frequency for count, frequency in counts.items())
            bands = Counter()
            for count, frequency in counts.items():
                bands[_count_band(count)] += frequency
            entities[key] = {
                "total": total, "max": max(counts, default=0),
                "mean": total / self.samples if self.samples else None,
                "count_bands": {band: bands[band] for band in COUNT_BANDS},
                "reference_capacity": capacity, "over_capacity_samples": over,
                "over_capacity_sample_fraction": over / self.samples if self.samples else None,
                "reference_excess_entities": excess,
                "reference_excess_entity_fraction": excess / total if total else 0.0,
            }
        return {
            "samples": self.samples, "occupied_bins": len(self.bins), "bins": _bin_rows(self.bins),
            "out_of_field_player_samples": self.out_of_field, "entities": entities,
            "missing_field_samples": dict(self.missing_fields),
            "missing_bullet_velocity_entities": self.missing_velocity_entities,
        }


def _object(value: object, fields: Iterable[str], location: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected an object")
    missing = set(fields) - value.keys()
    if missing:
        raise ValueError(f"{location}: missing required geometry fields {sorted(missing)}")
    return value


def _coordinates(value: object, fields: tuple[str, ...], location: str) -> dict[str, float]:
    data = _object(value, fields, location)
    coordinates = {}
    for field in fields:
        item = data[field]
        try:
            valid = type(item) in (int, float) and math.isfinite(item)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{location}.{field}: expected a finite number (not bool)")
        if field in ("width", "height") and item < 0:
            raise ValueError(f"{location}.{field}: must be nonnegative")
        coordinates[field] = float(item)
    return coordinates


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def _read_demonstrations(path: Path) -> _Counts:
    from .trajectories import open_trajectory_text

    statistics = _Counts()
    with open_trajectory_text(path, expected_kind="memory") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
                if (
                    not isinstance(row, dict) or type(row.get("schema_version")) is not int
                    or row["schema_version"] != 2
                    or "schema" in row and row["schema"] != "auto_th10.memory_transition"
                ):
                    raise ValueError("expected schema_version 2 demonstration geometry")
                observation = _object(
                    row.get("observation"),
                    ("player", *(item[0] for item in _DEMO_ENTITIES.values())), "observation",
                )
                player = _coordinates(observation["player"], ("x", "y"), "observation.player")
                counts = {}
                missing_velocity = 0
                for key, (field, geometry) in _DEMO_ENTITIES.items():
                    entities = observation[field]
                    if not isinstance(entities, list):
                        raise ValueError(f"observation.{field}: expected an array")
                    for index, entity in enumerate(entities):
                        _coordinates(entity, geometry, f"observation.{field}[{index}]")
                        if key == "enemy_bullets" and any(
                            entity.get(axis) is None for axis in ("dx", "dy")
                        ):
                            missing_velocity += 1
                    counts[key] = len(entities)
                missing = [
                    field for field in _UNUSED_FIELDS
                    if (row if field == "action" else observation).get(field) is None
                ]
                statistics.add(
                    (player["x"], player["y"]), counts,
                    missing_fields=missing, missing_velocity_entities=missing_velocity,
                )
            except (ValueError, TypeError, OverflowError, RecursionError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not statistics.samples:
        raise ValueError(f"{path}: no demonstration observations")
    return statistics


def build_coverage_report(
    trajectory: LegacyTrajectory, demonstrations: Path | None = None,
) -> dict[str, object]:
    """Compare retained legacy observations with each demo row's raw observation.

    Count-weighted coverage is the fraction of retained legacy samples whose
    joint bin has at least one demo sample. It is neither frame-weighted nor a
    distribution match; different sampling rates and coarse bins limit it.
    With no baseline all comparison results are unknown (JSON null).
    """
    legacy = _Counts()
    for sample in trajectory.samples:
        snapshot = sample.snapshot
        legacy.add(
            snapshot.player, {key: len(snapshot.observed[key]) for key in REFERENCE_CAPACITIES},
            missing_fields=[field for field in _UNUSED_FIELDS if snapshot.observed.get(field) is None],
            missing_velocity_entities=len(snapshot.observed["enemy_bullets"]),
        )
    demo = None if demonstrations is None else _read_demonstrations(demonstrations)
    covered = None if demo is None else legacy.bins.keys() & demo.bins.keys()
    covered_samples = None if covered is None else sum(legacy.bins[key] for key in covered)
    return {
        "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION,
        "status": "no_baseline" if demo is None else "compared",
        "interpretation": {
            "metric": "coarse_common_observation_occupancy_only",
            "is_safety_metric": False, "is_policy_skill_metric": False,
            "used_for_gradient": False, "used_for_curriculum_gate": False,
            "legacy_training_sampling_weight": 0,
            "sample_basis": "retained_legacy_samples; demo_observation_once_per_row; no_next_observation",
            "limitations": "coarse bins; unequal sampling rates; counts are not game time or distribution agreement",
            "excluded_from_bins": ["score", "lives", "power", "velocity", "action"],
            "entity_caps": "hypothetical reference budgets from training.legacy; no entities are dropped",
        },
        "binning": {
            "player_grid": [8, 10], "player_x_edges": list(range(-200, 201, 50)),
            "player_y_edges": list(range(0, 481, 48)), "count_bands": list(COUNT_BANDS),
            "edge_rule": "lower-inclusive, upper-exclusive; final upper edge included; out-of-field clamped",
        },
        "legacy": {
            "source_directory": str(trajectory.source), "raw_samples": len(trajectory.snapshots),
            "retained_samples": len(trajectory.samples), "filtered_tail_samples": trajectory.filtered_tail_samples,
            "continuous_intervals": [asdict(span) for span in trajectory.continuous_intervals],
            "frozen_segments": [asdict(span) for span in trajectory.frozen_segments],
            "usable_transition_count": sum(sample.usable for sample in trajectory.samples),
            "break_reason_counts": dict(Counter(reason for sample in trajectory.samples for reason in sample.break_reasons)),
            "continuity_heuristics": {
                "teleport_distance": trajectory.teleport_distance, "max_interval_s": trajectory.max_interval_s,
                "trim_frozen_tail": trajectory.trim_frozen_tail, "verified_gameplay": False,
            },
            **legacy.summary(),
        },
        "demonstrations": None if demo is None else {"path": str(demonstrations.resolve()), **demo.summary()},
        "comparison": {
            "legacy_occupied_bins": len(legacy.bins),
            "demo_occupied_bins": None if demo is None else len(demo.bins),
            "covered_legacy_bins": None if covered is None else len(covered),
            "occupied_bin_coverage": None if covered is None or not legacy.bins else len(covered) / len(legacy.bins),
            "covered_legacy_samples": covered_samples,
            "count_weighted_coverage": None if covered is None or not legacy.samples else covered_samples / legacy.samples,
            "legacy_only_bins": None if demo is None else _bin_rows({key: count for key, count in legacy.bins.items() if key not in demo.bins}),
        },
    }


def write_coverage_report(
    source: Path, output: Path, *, demonstrations: Path | None = None,
) -> dict[str, object]:
    """Validate inputs before exclusively creating a report outside the dataset."""
    trajectory = load_legacy_trajectory(source)
    target = output.resolve()
    roots = {source.resolve(), trajectory.source.resolve()}
    if trajectory.source.name.lower() == "label":
        roots.add(trajectory.source.parent)
        if trajectory.source.parent.name.lower() == "thdataset":
            roots.add(trajectory.source.parent.parent)
    if any(target.is_relative_to(root) for root in roots):
        raise ValueError(f"{output}: output must be outside the legacy source directory")
    if demonstrations is not None and (
        target == demonstrations.resolve()
        or demonstrations.is_dir() and target.is_relative_to(demonstrations.resolve())
    ):
        raise ValueError(f"{output}: output must not overwrite demonstration input")
    if output.exists() or output.is_symlink() or target.exists():
        raise FileExistsError(f"{output}: refusing to overwrite existing output")
    report = build_coverage_report(trajectory, demonstrations)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            created = True
            stream.write(payload)
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.coverage",
        description="Offline geometry coverage only; not safety, policy skill, gradients, or a curriculum gate.",
    )
    parser.add_argument("--legacy", type=Path, required=True, help="legacy label directory or trajectory dataset")
    parser.add_argument("--demonstrations", type=Path, help="memory dataset, schema-2 JSONL or JSONL.gz; omitted means no_baseline")
    parser.add_argument("--out", type=Path, required=True, help="new report JSON outside the source directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = write_coverage_report(args.legacy, args.out, demonstrations=args.demonstrations)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({"status": report["status"], "out": str(args.out), **report["comparison"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
