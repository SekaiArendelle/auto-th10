"""Offline import tests use tiny scenes and never load images or the game API."""

import contextlib
import copy
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, TextIO
from unittest import mock

from training import legacy


class LegacyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.labels = self.root / "thdataset" / "label"
        self.labels.mkdir(parents=True)
        self.images = self.root / "thdataset" / "image"
        self.images.mkdir()
        (self.images / "th10-fsl_0.png").write_bytes(b"must never be opened")
        self.base_time = 1_720_000_000.0

    def scene(self, x: float = 0.0, y: float = 400.0) -> dict[str, object]:
        return {
            "player": [x, y], "enemies": [], "enemy_bullets": [],
            "enemy_laser": [], "resources": [],
        }

    def write_scene(
        self, source_id: int, *, scene: dict[str, object] | None = None,
        offset_s: float | None = None, name: str | None = None,
    ) -> Path:
        path = self.labels / (name or f"th10-fsl_{source_id}.json")
        path.write_text(
            json.dumps(self.scene(float(source_id)) if scene is None else scene),
            encoding="utf-8",
        )
        offset = source_id * 0.125 if offset_s is None else offset_s
        ns = round(self.base_time * 1_000_000_000) + round(offset * 1_000_000_000)
        os.utime(path, ns=(ns, ns))
        return path

    def metadata(self, stat: os.stat_result, **changes: object) -> SimpleNamespace:
        fields = ("st_dev", "st_ino", "st_size", "st_mtime", "st_mtime_ns", "st_ctime_ns")
        return SimpleNamespace(**({key: getattr(stat, key) for key in fields} | changes))

    def import_dataset(self, name: str = "dataset", **kwargs: object) -> legacy.DatasetInfo:
        return legacy.import_legacy_dataset(
            self.labels, self.root / name, producer={"kind": "legacy", "name": "test fixture"},
            **kwargs,
        )

    def refresh_member(self, directory: Path, name: str) -> None:
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = (directory / name).read_bytes()
        entry = next(item for item in manifest["files"] if item["path"] == name)
        entry.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def replace_records(self, directory: Path, rows: list[dict[str, object]]) -> None:
        payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode("utf-8")
        (directory / "records.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))
        self.refresh_member(directory, "records.jsonl.gz")

    def replace_archive(self, directory: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> None:
        with tarfile.open(directory / "source-labels.tar.gz", "w|gz") as archive:
            for member, raw in members:
                archive.addfile(member, io.BytesIO(raw) if member.isfile() else None)
        self.refresh_member(directory, "source-labels.tar.gz")

    def test_package_root_links_are_rejected_before_resolving_public_inputs(self) -> None:
        from training import coverage

        self.write_scene(0)
        self.write_scene(1)
        dataset = self.import_dataset()
        alias = self.root / "alias"
        original_exists = Path.exists
        original_lstat = Path.lstat
        original_resolve = Path.resolve
        for mode, attributes in (
            (stat.S_IFLNK, 0),
            (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT),
        ):
            with self.subTest(mode=mode, attributes=attributes):
                def exists(path: Path) -> bool:
                    return path == alias / "manifest.json" or original_exists(path)

                def lstat(path: Path) -> object:
                    if path == alias:
                        return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                    return original_lstat(path)

                def resolve(path: Path, *args: object, **kwargs: object) -> Path:
                    if path == alias:
                        return dataset.directory
                    return original_resolve(path, *args, **kwargs)

                with (
                    mock.patch.object(Path, "exists", exists),
                    mock.patch.object(Path, "lstat", lstat),
                    mock.patch.object(Path, "resolve", resolve),
                ):
                    with self.assertRaisesRegex(legacy.LegacyValidationError, "symbolic links/junctions"):
                        legacy.load_legacy_trajectory(alias)
                    output = self.root / "coverage.json"
                    with self.assertRaisesRegex(legacy.LegacyValidationError, "symbolic links/junctions"):
                        coverage.write_coverage_report(alias, output)
                    self.assertFalse(output.exists())

    def test_numeric_order_gaps_and_nonuniform_intervals(self) -> None:
        self.write_scene(10, offset_s=0.75)
        self.write_scene(2, offset_s=0.5)
        self.write_scene(0, offset_s=0.0)
        self.write_scene(1, offset_s=0.125)

        trajectory = legacy.load_legacy_trajectory(self.labels)
        rows = [legacy.to_row(sample) for sample in trajectory.samples]
        summary = legacy.summarize_legacy_trajectory(trajectory)

        self.assertEqual([row["source_id"] for row in rows], [0, 1, 2, 10])
        self.assertEqual([row["sample_id"] for row in rows], [0, 1, 2, 3])
        self.assertEqual([row["elapsed_s"] for row in rows], [0.125, 0.375, 0.25, None])
        self.assertEqual(rows[2]["next_player"], [10.0, 400.0])
        self.assertEqual(rows[2]["continuity"]["missing_ids"], [{"start": 3, "end": 9, "count": 7}])
        self.assertIsNone(rows[2]["weak_annotation"])
        self.assertEqual(summary["missing_id_count"], 7)
        self.assertEqual(summary["continuous_intervals"]["items"], [{
            "start_source_id": 0, "end_source_id": 2, "sample_count": 3,
            "estimated_duration_s": 0.5,
        }])
        self.assertEqual(summary["usable_transition_count"], 2)
        self.assertEqual(summary["clock"]["raw_estimated_duration_s"], 0.75)

    def test_rows_preserve_unknown_fields_and_never_fill_gameplay_data(self) -> None:
        scene = self.scene()
        scene.update({
            "enemies": [[1, 2, 3, 4]], "enemy_bullets": [[3, 4, 5, 6]],
            "enemy_laser": [[5, 6, 7, 8, 0.75]], "resources": [[7, 8]],
            "unknown": {"nested": [None, True, "原始字段", {"capture": 7}]},
        })
        path = self.write_scene(0, scene=scene)
        self.write_scene(1)

        trajectory = legacy.load_legacy_trajectory(self.labels)
        snapshot = trajectory.snapshots[0]
        row = legacy.to_row(trajectory.samples[0])

        self.assertEqual(row["schema"], legacy.SCHEMA_NAME)
        self.assertEqual(row["schema_version"], legacy.SCHEMA_VERSION)
        self.assertEqual(row["observed"], scene)
        self.assertEqual(row["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(row["source_mtime_ns"], path.stat().st_mtime_ns)
        self.assertEqual(row["estimated_time_s"], path.stat().st_mtime)
        self.assertEqual(row["time_basis"], "filesystem_mtime_wall_clock_estimate")
        for key in ("score", "lives", "power", "velocity", "actions", "action", "frames", "reward"):
            self.assertNotIn(key, row["observed"])
            self.assertNotIn(key, row)
        self.assertEqual(row["weak_annotation"]["supervision"], "weak")
        self.assertFalse(row["weak_annotation"]["is_action_label"])
        self.assertEqual(row["weak_annotation"]["delta_player"], [1.0, 0.0])
        with self.assertRaises(FrozenInstanceError):
            snapshot.source_id = 5
        with self.assertRaises(TypeError):
            snapshot.observed["score"] = 0
        with self.assertRaises(TypeError):
            snapshot.observed["unknown"]["nested"][3]["capture"] = 0
        row["observed"]["player"][0] = 999
        self.assertEqual(snapshot.player, (0.0, 400.0))

    def test_all_supported_roots_read_only_labels_and_never_images(self) -> None:
        self.write_scene(0)
        original_open = Path.open
        original_iterdir = Path.iterdir

        def guarded_open(path: Path, mode: str, *args: object, **kwargs: object) -> BinaryIO:
            self.assertEqual(path.parent, self.labels)
            self.assertEqual(mode, "rb")
            return original_open(path, mode, *args, **kwargs)

        def guarded_iterdir(path: Path) -> Iterator[Path]:
            self.assertEqual(path, self.labels)
            return original_iterdir(path)

        with (
            mock.patch.object(Path, "open", guarded_open),
            mock.patch.object(Path, "iterdir", guarded_iterdir),
        ):
            for source in (self.root, self.root / "thdataset", self.labels):
                with self.subTest(source=source):
                    trajectory = legacy.load_legacy_trajectory(source)
                    self.assertEqual(len(trajectory.samples), 1)

    def test_repeated_frozen_suffix_keeps_one_and_audits_raw_samples(self) -> None:
        self.write_scene(0, scene=self.scene(0))
        for source_id in (1, 2, 3, 4):
            self.write_scene(source_id, scene=self.scene(10))

        trajectory = legacy.load_legacy_trajectory(self.labels)
        summary = legacy.summarize_legacy_trajectory(trajectory)

        self.assertEqual(len(trajectory.snapshots), 5)
        self.assertEqual([sample.snapshot.source_id for sample in trajectory.samples], [0, 1])
        self.assertEqual(summary["filtered_tail_samples"], 3)
        self.assertEqual(summary["raw_samples"], 5)
        self.assertEqual(summary["exported_samples"], 2)
        self.assertEqual(summary["frozen_segments"]["items"][0], {
            "start_source_id": 1, "end_source_id": 4, "sample_count": 4,
            "estimated_duration_s": 0.375,
        })
        self.assertEqual(summary["clock"]["raw_estimated_duration_s"], 0.5)
        self.assertEqual(summary["clock"]["exported_estimated_duration_s"], 0.125)
        last = legacy.to_row(trajectory.samples[-1])
        self.assertEqual(last["continuity"]["break_reasons"], ["trimmed_frozen_tail"])
        self.assertIsNone(last["next_player"])
        self.assertIsNone(last["elapsed_s"])

        kept = legacy.load_legacy_trajectory(self.labels, trim_frozen_tail=False)
        self.assertEqual(len(kept.samples), 5)
        self.assertEqual(kept.filtered_tail_samples, 0)
        self.assertFalse(kept.samples[1].usable)
        self.assertTrue(kept.samples[1].repeated_scene)
        self.assertIsNone(legacy.to_row(kept.samples[1])["weak_annotation"])

    def test_internal_frozen_segments_break_intervals_without_deleting_rows(self) -> None:
        for source_id, x in enumerate((0, 1, 1, 1, 2, 3)):
            self.write_scene(source_id, scene=self.scene(x))
        trajectory = legacy.load_legacy_trajectory(self.labels)

        self.assertEqual(len(trajectory.samples), 6)
        self.assertEqual(trajectory.filtered_tail_samples, 0)
        self.assertEqual(
            [(span.start_source_id, span.end_source_id) for span in trajectory.continuous_intervals],
            [(0, 1), (3, 5)],
        )
        self.assertEqual(trajectory.frozen_segments[0].sample_count, 3)

    def test_same_player_is_not_a_frozen_scene_and_unknowns_affect_equality(self) -> None:
        first, second = self.scene(), self.scene()
        second["enemy_bullets"] = [[0, 0, 1, 1]]
        third = dict(second, metadata={"note": "changed"})
        for source_id, scene in enumerate((first, second, third)):
            self.write_scene(source_id, scene=scene)
        trajectory = legacy.load_legacy_trajectory(self.labels)

        self.assertEqual(trajectory.frozen_segments, ())
        self.assertEqual(len(trajectory.samples), 3)
        self.assertTrue(trajectory.samples[0].usable)
        self.assertEqual(legacy.to_row(trajectory.samples[0])["weak_annotation"]["delta_player"], [0.0, 0.0])

    def test_repeat_equality_preserves_unknown_json_types_and_ignores_object_key_order(self) -> None:
        self.write_scene(0, scene=dict(self.scene(), unknown=True))
        self.write_scene(1, scene=dict(self.scene(), unknown=1))
        self.write_scene(2, scene=dict(self.scene(), unknown=1.0))
        trajectory = legacy.load_legacy_trajectory(self.labels)
        self.assertEqual(trajectory.filtered_tail_samples, 0)
        self.assertEqual(trajectory.frozen_segments, ())
        self.assertEqual(len({snapshot.scene_sha256 for snapshot in trajectory.snapshots}), 3)

        # Whitespace and JSON object key order do not change a scene.
        path = self.write_scene(3, scene=dict(self.scene(), unknown=1.0))
        value = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(dict(reversed(list(value.items()))), indent=2), encoding="utf-8")
        repeated = legacy.load_legacy_trajectory(self.labels)
        self.assertEqual(repeated.filtered_tail_samples, 1)
        self.assertEqual(repeated.snapshots[2].scene_sha256, repeated.snapshots[3].scene_sha256)
        self.assertNotEqual(repeated.snapshots[2].source_sha256, repeated.snapshots[3].source_sha256)

    def test_identical_scenes_across_missing_ids_are_not_a_frozen_suffix(self) -> None:
        self.write_scene(0, scene=self.scene())
        self.write_scene(2, scene=self.scene())
        trajectory = legacy.load_legacy_trajectory(self.labels)

        self.assertEqual(trajectory.filtered_tail_samples, 0)
        self.assertEqual(trajectory.frozen_segments, ())
        self.assertEqual(trajectory.samples[0].missing_ids, (1, 1))

    def test_all_identical_input_retains_a_single_sample(self) -> None:
        for source_id in range(3):
            self.write_scene(source_id, scene=self.scene())
        trajectory = legacy.load_legacy_trajectory(self.labels)

        self.assertEqual(len(trajectory.samples), 1)
        self.assertEqual(trajectory.filtered_tail_samples, 2)
        self.assertEqual(trajectory.continuous_intervals, ())
        self.assertIsNone(legacy.to_row(trajectory.samples[0])["next_source_id"])

    def test_nonincreasing_and_long_clocks_are_flagged_without_fps_repairs(self) -> None:
        for source_id, offset in enumerate((0.0, 0.25, 0.25, 0.125, 3.0, 3.125)):
            self.write_scene(source_id, offset_s=offset)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        rows = [legacy.to_row(sample) for sample in trajectory.samples]
        summary = legacy.summarize_legacy_trajectory(trajectory)

        self.assertEqual(rows[1]["continuity"]["wall_clock_delta_s"], 0.0)
        self.assertEqual(rows[2]["continuity"]["wall_clock_delta_s"], -0.125)
        for index in (1, 2):
            self.assertIsNone(rows[index]["elapsed_s"])
            self.assertIsNone(rows[index]["weak_annotation"])
            self.assertIn("nonpositive_mtime_delta", rows[index]["continuity"]["break_reasons"])
        self.assertEqual(rows[3]["elapsed_s"], 2.875)
        self.assertIn("long_wall_clock_interval", rows[3]["continuity"]["break_reasons"])
        self.assertIsNone(summary["clock"]["raw_estimated_duration_s"])
        self.assertEqual(summary["clock"]["nonpositive_intervals"], 2)
        self.assertEqual(summary["clock"]["long_intervals"], 1)
        self.assertEqual(summary["usable_transition_count"], 2)
        self.assertFalse(summary["clock"]["is_game_time"])

    def test_invalid_mtime_metadata_stays_unknown_and_breaks_both_edges(self) -> None:
        self.write_scene(0)
        invalid = self.write_scene(1)
        self.write_scene(2)
        original_stat = Path.stat
        original_fstat = os.fstat
        invalid_inode = invalid.stat().st_ino

        for bad_seconds, bad_ns in (
            (math.nan, 123), (math.inf, 123), (-1.0, -1), (0.0, 0),
            (1.0, None), ("yesterday", 123), (True, 123), (1.0, 10**12),
        ):
            with self.subTest(seconds=bad_seconds, ns=bad_ns):
                def fake_stat(path: Path, *args: object, **kwargs: object) -> object:
                    stat = original_stat(path, *args, **kwargs)
                    if path == invalid:
                        return self.metadata(stat, st_mtime=bad_seconds, st_mtime_ns=bad_ns)
                    return stat

                def fake_fstat(fd: int) -> object:
                    stat = original_fstat(fd)
                    if stat.st_ino == invalid_inode:
                        return self.metadata(stat, st_mtime=bad_seconds, st_mtime_ns=bad_ns)
                    return stat

                with (
                    mock.patch.object(Path, "stat", fake_stat),
                    mock.patch.object(os, "fstat", fake_fstat),
                ):
                    trajectory = legacy.load_legacy_trajectory(self.labels)
                rows = [legacy.to_row(sample) for sample in trajectory.samples]
                self.assertIsNone(rows[1]["estimated_time_s"])
                self.assertIsNone(rows[1]["source_mtime_ns"])
                self.assertIn("invalid_mtime", rows[1]["clock_issue"])
                for index in (0, 1):
                    self.assertIsNone(rows[index]["elapsed_s"])
                    self.assertIn("invalid_mtime", rows[index]["continuity"]["break_reasons"])
                summary = legacy.summarize_legacy_trajectory(trajectory)
                self.assertEqual(summary["clock"]["invalid_mtime_samples"], 1)
                self.assertIsNone(summary["clock"]["raw_estimated_duration_s"])
                json.dumps(summary, allow_nan=False)
                json.dumps(rows, allow_nan=False)

    def test_submicrosecond_mtime_differences_use_original_integer_metadata(self) -> None:
        self.write_scene(0)
        self.write_scene(1)
        original_stat = Path.stat
        original_fstat = os.fstat
        times = {"th10-fsl_0.json": 1_720_000_000_000_000_000, "th10-fsl_1.json": 1_720_000_000_000_000_100}
        inode_times = {original_stat(self.labels / name).st_ino: value for name, value in times.items()}

        def fake_stat(path: Path, *args: object, **kwargs: object) -> object:
            stat = original_stat(path, *args, **kwargs)
            if path.name in times:
                return self.metadata(stat, st_mtime=self.base_time, st_mtime_ns=times[path.name])
            return stat

        def fake_fstat(fd: int) -> object:
            stat = original_fstat(fd)
            if stat.st_ino in inode_times:
                return self.metadata(stat, st_mtime=self.base_time, st_mtime_ns=inode_times[stat.st_ino])
            return stat

        with mock.patch.object(Path, "stat", fake_stat), mock.patch.object(os, "fstat", fake_fstat):
            trajectory = legacy.load_legacy_trajectory(self.labels)
        self.assertEqual(trajectory.samples[0].elapsed_s, 1e-7)
        self.assertTrue(trajectory.samples[0].usable)

    def test_teleport_is_only_a_heuristic_boundary_and_does_not_infer_bomb(self) -> None:
        for source_id, x in enumerate((0, 1, 201, 202)):
            self.write_scene(source_id, scene=self.scene(x))
        trajectory = legacy.load_legacy_trajectory(self.labels)
        row = legacy.to_row(trajectory.samples[1])

        self.assertTrue(row["continuity"]["teleport_suspected"])
        self.assertEqual(row["next_player"], [201.0, 400.0])
        self.assertIsNone(row["weak_annotation"])
        self.assertNotIn("bomb", row)
        self.assertEqual(len(trajectory.continuous_intervals), 2)
        relaxed = legacy.load_legacy_trajectory(self.labels, teleport_distance=250.0)
        self.assertTrue(relaxed.samples[1].usable)

    def test_entity_statistics_count_raw_data_and_measure_hypothetical_loss(self) -> None:
        scene = self.scene()
        scene["enemy_bullets"] = [[i, 0, 1, 1] for i in range(100)]
        for source_id in range(3):
            self.write_scene(source_id, scene=scene)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        stats = legacy.summarize_legacy_trajectory(trajectory)["entities"]["enemy_bullets"]

        self.assertEqual(stats["total"], 300)
        self.assertEqual(stats["max"], 100)
        self.assertEqual(stats["mean"], 100)
        self.assertEqual(stats["reference_capacity"], 64)
        self.assertEqual(stats["reference_dropped_entities"], 108)
        self.assertEqual(stats["reference_truncation_fraction"], 0.36)
        self.assertEqual(stats["over_capacity_sample_fraction"], 1.0)
        self.assertEqual(stats["export_cap_truncation_fraction"], 0.0)
        self.assertEqual(stats["tail_filtered_entities"], 200)
        self.assertEqual(stats["exported_entities"], 100)
        self.assertIsNone(stats["export_entity_cap"])
        self.assertEqual(len(legacy.to_row(trajectory.samples[0])["observed"]["enemy_bullets"]), 100)

    def test_summary_details_are_bounded_but_counts_are_complete(self) -> None:
        for source_id in range(0, 60, 2):
            self.write_scene(source_id)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        summary = legacy.summarize_legacy_trajectory(trajectory, detail_limit=2)
        full = legacy.summarize_legacy_trajectory(trajectory, detail_limit=None)

        self.assertEqual(summary["missing_id_count"], 29)
        self.assertEqual(summary["missing_ids"]["count"], 29)
        self.assertEqual(len(summary["missing_ids"]["items"]), 2)
        self.assertEqual(summary["missing_ids"]["omitted"], 27)
        self.assertEqual(len(full["missing_ids"]["items"]), 29)
        self.assertEqual(full["missing_ids"]["omitted"], 0)

    def test_huge_id_gap_is_represented_as_a_range(self) -> None:
        self.write_scene(0)
        self.write_scene(10**20, offset_s=0.5, scene=self.scene(1))
        trajectory = legacy.load_legacy_trajectory(self.labels)
        summary = legacy.summarize_legacy_trajectory(trajectory)

        self.assertEqual(summary["missing_id_count"], 10**20 - 1)
        self.assertEqual(len(summary["missing_ids"]["items"]), 1)

    def test_missing_scene_fields_are_rejected_instead_of_defaulted(self) -> None:
        for key in ("player", *legacy.ENTITY_WIDTHS):
            with self.subTest(key=key):
                scene = self.scene()
                del scene[key]
                self.write_scene(0, scene=scene)
                with self.assertRaisesRegex(legacy.LegacyValidationError, f"missing required scene field '{key}'"):
                    legacy.load_legacy_trajectory(self.labels)

    def test_wrong_shapes_types_and_negative_sizes_are_rejected_with_locations(self) -> None:
        cases = (
            ("player", [0]), ("player", [True, 1]), ("player", ["0", 1]),
            ("enemies", {}), ("enemies", [[0, 0, 1]]),
            ("enemies", [[0, 0, -1, 2]]), ("enemy_bullets", [[0, 0, 1, 2, 3]]),
            ("enemy_laser", [[0, 0, 1, 2]]), ("resources", [[1, 2, 3]]),
            ("resources", [None]),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                scene = self.scene()
                scene[key] = value
                self.write_scene(0, scene=scene)
                with self.assertRaisesRegex(legacy.LegacyValidationError, rf"th10-fsl_0\.json\.{key}"):
                    legacy.load_legacy_trajectory(self.labels)

    def test_nonfinite_numbers_in_known_and_unknown_fields_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf, 10**400):
            with self.subTest(value=value):
                self.write_scene(0, scene=self.scene(value))
                with self.assertRaisesRegex(legacy.LegacyValidationError, r"th10-fsl_0\.json.*finite"):
                    legacy.load_legacy_trajectory(self.labels)
        path = self.write_scene(0)
        path.write_text(json.dumps(dict(self.scene(), extra={"nested": [1.0]})).replace("1.0", "1e999"), encoding="utf-8")
        with self.assertRaisesRegex(legacy.LegacyValidationError, r"extra\.nested\[0\].*finite"):
            legacy.load_legacy_trajectory(self.labels)

    def test_nonfinite_derived_displacement_is_rejected(self) -> None:
        self.write_scene(0, scene=self.scene(-1e308))
        self.write_scene(1, scene=self.scene(1e308))
        with self.assertRaisesRegex(legacy.LegacyValidationError, "displacement is not finite"):
            legacy.load_legacy_trajectory(self.labels)

    def test_malformed_json_encoding_root_and_duplicate_keys_fail_clearly(self) -> None:
        path = self.write_scene(0)
        for contents, message in (
            (b"{bad}", "cannot read scene"), (b"\xff", "cannot read scene"),
            (b"[]", "expected a JSON object"),
            (b'{"player":[0,1],"player":[1,2]}', "duplicate JSON key 'player'"),
            (b'{"unknown":{"x":1,"x":2}}', "duplicate JSON key 'x'"),
        ):
            with self.subTest(contents=contents):
                path.write_bytes(contents)
                with self.assertRaisesRegex(legacy.LegacyValidationError, message):
                    legacy.load_legacy_trajectory(self.labels)

    def test_malformed_names_nonfiles_and_mixed_prefixes_are_not_skipped(self) -> None:
        good = self.write_scene(0)
        for name in ("notes.json", "th10-fsl_-1.json", "th10-fsl_1x.json", "thumbnail.png"):
            with self.subTest(name=name):
                path = self.labels / name
                path.write_bytes(b"not read")
                try:
                    with self.assertRaisesRegex(legacy.LegacyValidationError, "malformed label name"):
                        legacy.load_legacy_trajectory(self.labels)
                finally:
                    path.unlink()
        child = self.labels / "th10-fsl_1.json"
        child.mkdir()
        with self.assertRaisesRegex(legacy.LegacyValidationError, "non-file"):
            legacy.load_legacy_trajectory(self.labels)
        child.rmdir()
        self.write_scene(1, name="other_1.json")
        with self.assertRaisesRegex(legacy.LegacyValidationError, "mixed filename prefixes"):
            legacy.load_legacy_trajectory(self.labels)
        self.assertTrue(good.exists())

    def test_duplicate_numeric_ids_are_rejected_even_with_different_names(self) -> None:
        self.write_scene(1)
        self.write_scene(1, name="th10-fsl_01.json")
        with self.assertRaisesRegex(legacy.LegacyValidationError, "duplicate source ID 1"):
            legacy.load_legacy_trajectory(self.labels)

    def test_bare_numeric_names_and_utf8_bom_are_supported(self) -> None:
        path = self.write_scene(0, name="0.json")
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        trajectory = legacy.load_legacy_trajectory(self.labels)
        self.assertEqual(trajectory.snapshots[0].source_file, "0.json")

    def test_empty_missing_directory_and_nonpositive_options_fail(self) -> None:
        with self.assertRaisesRegex(legacy.LegacyValidationError, "no label JSON"):
            legacy.load_legacy_trajectory(self.labels)
        with self.assertRaisesRegex(legacy.LegacyValidationError, "existing label directory"):
            legacy.load_legacy_trajectory(self.root / "missing")
        self.write_scene(0)
        for value in (0, -1, math.nan, math.inf, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    legacy.load_legacy_trajectory(self.labels, teleport_distance=value)
                with self.assertRaises(ValueError):
                    legacy.load_legacy_trajectory(self.labels, max_interval_s=value)

    def test_cli_writes_versioned_jsonl_and_summary_to_new_destinations(self) -> None:
        for source_id in (2, 0, 1):
            self.write_scene(source_id)
        output = self.root / "runs" / "legacy" / "trajectory.jsonl"
        summary_path = output.with_name("summary.json")
        stdout = io.StringIO()
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.labels.iterdir()}

        with contextlib.redirect_stdout(stdout):
            result = legacy.main([
                "--source", str(self.root), "--out", str(output), "--summary", str(summary_path),
            ])
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(result, 0)
        self.assertEqual(len(stdout.getvalue().splitlines()), 1)
        self.assertEqual(json.loads(stdout.getvalue()), summary)
        self.assertEqual(summary["raw_samples"], 3)
        self.assertEqual([row["source_id"] for row in rows], [0, 1, 2])
        self.assertEqual(rows[-1]["continuity"]["break_reasons"], ["end_of_source"])
        self.assertEqual(before, {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.labels.iterdir()})

    def test_cli_stdout_is_bounded_and_summary_file_has_all_diagnostics(self) -> None:
        for source_id in range(0, 60, 2):
            self.write_scene(source_id)
        output = self.root / "trajectory.jsonl"
        summary_path = self.root / "summary.json"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            legacy.main([
                "--source", str(self.labels), "--out", str(output), "--summary", str(summary_path),
            ])
        bounded = json.loads(stdout.getvalue())
        complete = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(len(stdout.getvalue().splitlines()), 1)
        self.assertEqual(len(bounded["missing_ids"]["items"]), 20)
        self.assertEqual(bounded["missing_ids"]["omitted"], 9)
        self.assertEqual(len(complete["missing_ids"]["items"]), 29)

    def test_cli_keep_tail_and_custom_thresholds_are_applied(self) -> None:
        self.write_scene(0, scene=self.scene(0))
        self.write_scene(1, scene=self.scene(200), offset_s=2.0)
        self.write_scene(2, scene=self.scene(200), offset_s=2.125)
        output = self.root / "trajectory.jsonl"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            legacy.main([
                "--source", str(self.labels), "--out", str(output), "--keep-frozen-tail",
                "--teleport-distance", "250", "--max-interval-s", "3",
            ])
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["exported_samples"], 3)
        self.assertEqual(summary["filtered_tail_samples"], 0)
        self.assertEqual(summary["usable_transition_count"], 1)
        self.assertEqual(summary["teleports_suspected"]["count"], 0)

    def test_cli_module_runs_without_loading_native_or_training_stack(self) -> None:
        self.write_scene(0)
        output = self.root / "trajectory.jsonl"
        result = subprocess.run(
            [sys.executable, "-m", "training.legacy", "--source", str(self.labels), "--out", str(output)],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(result.stdout)["exported_samples"], 1)
        self.assertEqual(result.stderr, "")

    def test_existing_output_or_summary_is_never_overwritten(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output, summary = self.root / "trajectory.jsonl", self.root / "summary.json"
        for existing, other in ((output, summary), (summary, output)):
            with self.subTest(existing=existing):
                existing.write_bytes(b"human-owned")
                try:
                    with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                        legacy.write_legacy_trajectory(trajectory, output, summary_path=summary)
                    self.assertEqual(existing.read_bytes(), b"human-owned")
                    self.assertFalse(other.exists())
                finally:
                    existing.unlink()
        with self.assertRaisesRegex(ValueError, "destinations must be different"):
            legacy.write_legacy_trajectory(trajectory, output, summary_path=output)
        self.assertFalse(output.exists())

    def test_writer_refuses_to_create_outputs_in_original_labels(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        with self.assertRaisesRegex(ValueError, "outside the source"):
            legacy.write_legacy_trajectory(trajectory, self.labels / "export.jsonl")
        self.assertFalse((self.labels / "export.jsonl").exists())

    def test_nested_label_junction_is_canonicalized_before_output_protection(self) -> None:
        self.write_scene(0)
        alias = self.root / "alias"
        alias_label = alias / "label"
        alias_label.mkdir(parents=True)
        original_resolve = Path.resolve

        def resolve_junction(path: Path, *args: object, **kwargs: object) -> Path:
            # Model a Windows junction without requiring symlink privileges.
            return original_resolve(self.labels if path == alias_label else path, *args, **kwargs)

        with mock.patch.object(Path, "resolve", resolve_junction):
            trajectory = legacy.load_legacy_trajectory(alias)
            self.assertEqual(trajectory.source, self.labels)
            with self.assertRaisesRegex(ValueError, "outside the source"):
                legacy.write_legacy_trajectory(trajectory, self.labels / "export.jsonl")

    def test_failed_exclusive_creation_and_serialization_remove_only_our_files(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output = self.root / "trajectory.jsonl"
        # A parent that is a file makes the second destination impossible.
        blocker = self.root / "blocker"
        blocker.write_bytes(b"keep")
        with self.assertRaises(OSError):
            legacy.write_legacy_trajectory(trajectory, output, summary_path=blocker / "summary.json")
        self.assertFalse(output.exists())
        self.assertEqual(blocker.read_bytes(), b"keep")
        summary = self.root / "summary.json"
        with mock.patch.object(legacy, "to_row", side_effect=RuntimeError("write interrupted")):
            with self.assertRaisesRegex(RuntimeError, "write interrupted"):
                legacy.write_legacy_trajectory(trajectory, output, summary_path=summary)
        self.assertFalse(output.exists())
        self.assertFalse(summary.exists())

    def test_unreadable_source_is_a_located_validation_error(self) -> None:
        path = self.write_scene(0)
        with mock.patch.object(Path, "open", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(legacy.LegacyValidationError, r"th10-fsl_0\.json.*denied"):
                legacy.load_legacy_trajectory(self.labels)
        self.assertTrue(path.exists())

    def test_exclusive_create_race_preserves_the_competing_output(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output, summary = self.root / "trajectory.jsonl", self.root / "summary.json"
        original_open = Path.open

        def racing_open(path: Path, *args: object, **kwargs: object) -> TextIO:
            if path == summary:
                with original_open(path, "w", encoding="utf-8") as stream:
                    stream.write("someone else won")
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", racing_open):
            with self.assertRaises(FileExistsError):
                legacy.write_legacy_trajectory(trajectory, output, summary_path=summary)
        self.assertFalse(output.exists())
        self.assertEqual(summary.read_text(encoding="utf-8"), "someone else won")

    def test_source_modified_during_read_is_rejected(self) -> None:
        path = self.write_scene(0)
        original_fstat = os.fstat
        reads = 0

        def changed_fstat(fd: int) -> os.stat_result:
            nonlocal reads
            reads += 1
            if reads == 2:
                path.write_text(json.dumps(self.scene(123.0)), encoding="utf-8")
            return original_fstat(fd)

        with mock.patch.object(os, "fstat", changed_fstat):
            with self.assertRaisesRegex(legacy.LegacyValidationError, "source changed while reading"):
                legacy.load_legacy_trajectory(self.labels)

    def test_windows_path_creation_time_difference_does_not_fake_a_source_change(self) -> None:
        path = self.write_scene(0)
        original_stat = Path.stat

        def cached_creation_time(current: Path, *args: object, **kwargs: object) -> object:
            stat = original_stat(current, *args, **kwargs)
            if current == path:
                return self.metadata(stat, st_ctime_ns=stat.st_ctime_ns - 1_000_000)
            return stat

        with mock.patch.object(Path, "is_file", return_value=True), mock.patch.object(Path, "stat", cached_creation_time):
            trajectory = legacy.load_legacy_trajectory(self.labels)
        self.assertEqual(len(trajectory.samples), 1)
        self.assertIsNone(trajectory.snapshots[0].clock_issue)

    def test_source_path_replaced_after_read_is_rejected(self) -> None:
        path = self.write_scene(0)
        original_stat = Path.stat

        def replaced_stat(current: Path, *args: object, **kwargs: object) -> object:
            stat = original_stat(current, *args, **kwargs)
            # Keep is_file checks real; the final stat sees a different file ID.
            if current == path and kwargs.get("follow_symlinks") is not False:
                return self.metadata(stat, st_ino=stat.st_ino + 1)
            return stat

        with mock.patch.object(Path, "is_file", return_value=True), mock.patch.object(Path, "stat", replaced_stat):
            with self.assertRaisesRegex(legacy.LegacyValidationError, "source changed while reading"):
                legacy.load_legacy_trajectory(self.labels)

    def test_rollback_preserves_a_replacement_created_after_streams_close(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output, summary = self.root / "trajectory.jsonl", self.root / "summary.json"
        replacement = self.root / "competing.jsonl"
        replacement.write_bytes(b"belongs to someone else")
        original_exit = legacy.ExitStack.__exit__

        def replace_after_close(
            stack: legacy.ExitStack, *args: object,
        ) -> bool | None:
            result = original_exit(stack, *args)
            if replacement.exists() and output.exists():
                os.replace(replacement, output)
            return result

        original_error = ValueError("serialization failed")
        with (
            mock.patch.object(legacy.ExitStack, "__exit__", replace_after_close),
            mock.patch.object(legacy, "to_row", side_effect=original_error),
        ):
            with self.assertRaises(ValueError) as caught:
                legacy.write_legacy_trajectory(trajectory, output, summary_path=summary)
        self.assertIs(caught.exception, original_error)
        self.assertEqual(output.read_bytes(), b"belongs to someone else")
        self.assertFalse(summary.exists())
        self.assertTrue(any("ownership cannot be confirmed" in note for note in original_error.__notes__))

    def test_cleanup_failure_keeps_original_error_and_attempts_other_files(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output, summary = self.root / "trajectory.jsonl", self.root / "summary.json"
        original_unlink = Path.unlink
        original_error = ValueError("serialization failed")

        def partial_unlink(path: Path, *args: object, **kwargs: object) -> None:
            if path == output:
                raise PermissionError("output is locked")
            original_unlink(path, *args, **kwargs)

        with (
            mock.patch.object(legacy, "to_row", side_effect=original_error),
            mock.patch.object(Path, "unlink", partial_unlink),
        ):
            with self.assertRaises(ValueError) as caught:
                legacy.write_legacy_trajectory(trajectory, output, summary_path=summary)
        self.assertIs(caught.exception, original_error)
        self.assertTrue(output.exists())
        self.assertFalse(summary.exists())
        self.assertTrue(any(str(output) in note and "locked" in note for note in original_error.__notes__))

    def test_uncertain_file_identity_retains_partials_and_reports_them(self) -> None:
        self.write_scene(0)
        trajectory = legacy.load_legacy_trajectory(self.labels)
        output = self.root / "trajectory.jsonl"
        original_error = ValueError("serialization failed")
        with (
            mock.patch.object(legacy, "_file_identity", return_value=None),
            mock.patch.object(legacy, "to_row", side_effect=original_error),
        ):
            with self.assertRaises(ValueError) as caught:
                legacy.write_legacy_trajectory(trajectory, output)
        self.assertIs(caught.exception, original_error)
        self.assertTrue(output.exists())
        self.assertTrue(any(str(output) in note for note in original_error.__notes__))

    def test_cli_reports_cleanup_notes_in_addition_to_original_error(self) -> None:
        self.write_scene(0)
        output = self.root / "trajectory.jsonl"
        stderr = io.StringIO()
        with (
            mock.patch.object(legacy, "to_row", side_effect=ValueError("serialization failed")),
            mock.patch.object(Path, "unlink", side_effect=PermissionError("output is locked")),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit):
                legacy.main(["--source", str(self.labels), "--out", str(output)])
        self.assertIn("serialization failed", stderr.getvalue())
        self.assertIn("output is locked", stderr.getvalue())
        self.assertIn(str(output), stderr.getvalue())
        self.assertTrue(output.exists())

    def test_dataset_import_retains_every_frozen_tail_row_and_recomputes_default_analysis(self) -> None:
        from training.trajectories import iter_rows

        self.write_scene(0)
        for source_id in range(1, 35):
            self.write_scene(source_id, scene=self.scene(10))
        original = legacy.load_legacy_trajectory(self.labels)
        info = self.import_dataset(metadata={"unknown_metadata": {"kept": [True, "原始"]}})
        rows = list(iter_rows(info.directory, expected_kind="legacy"))
        packaged = legacy.load_legacy_trajectory(info.directory)
        complete = legacy.load_legacy_trajectory(info.directory, trim_frozen_tail=False)

        self.assertEqual(info.record_count, 35)
        self.assertEqual([row["source_id"] for row in rows], list(range(35)))
        self.assertEqual(rows[-1]["continuity"]["break_reasons"], ["end_of_source"])
        self.assertEqual(packaged.filtered_tail_samples, 33)
        self.assertEqual(packaged.snapshots, original.snapshots)
        self.assertEqual(packaged.samples, original.samples)
        self.assertEqual(packaged.continuous_intervals, original.continuous_intervals)
        self.assertEqual(len(complete.samples), 35)
        self.assertEqual(complete.filtered_tail_samples, 0)
        before = legacy.summarize_legacy_trajectory(original)
        after = legacy.summarize_legacy_trajectory(packaged)
        before.pop("source_directory")
        after.pop("source_directory")
        self.assertEqual(after, before)
        self.assertFalse(info.manifest["capabilities"]["supervised_training"])
        self.assertFalse(info.manifest["capabilities"]["executed_actions"])
        self.assertEqual(info.manifest["metadata"]["unknown_metadata"], {"kept": [True, "原始"]})
        summary = json.loads((info.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["raw_samples"], 35)
        self.assertEqual(summary["filtered_tail_samples"], 33)
        self.assertTrue(summary["heuristics"]["trim_frozen_tail"])

    def test_dataset_keeps_original_bytes_unknown_types_and_nanosecond_clock_offline(self) -> None:
        from training.trajectories import iter_rows

        scene = dict(self.scene(), future={"nested": [None, True, 1, 1.0, "原始字段"]})
        path = self.write_scene(0, scene=scene)
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps(scene, ensure_ascii=False, indent=2).encode("utf-8") + b"\r\n")
        ns = 1_720_000_000_000_000_100
        os.utime(path, ns=(ns, ns))
        self.write_scene(1)
        originals = {item.name: (item.read_bytes(), item.stat().st_mtime_ns) for item in self.labels.iterdir()}
        expected = legacy.load_legacy_trajectory(self.labels)
        info = self.import_dataset()
        rows = list(iter_rows(info.directory, expected_kind="legacy"))
        with tarfile.open(info.directory / "source-labels.tar.gz", "r|gz") as archive:
            names = []
            for member in archive:
                names.append(member.name)
                self.assertTrue(member.isfile())
                self.assertEqual(Path(member.name).name, member.name)
                with archive.extractfile(member) as stream:
                    raw = stream.read()
                self.assertEqual(raw, originals[member.name][0])
                row = next(row for row in rows if row["source_file"] == member.name)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row["source_sha256"])
                self.assertEqual(row["source_mtime_ns"], originals[member.name][1])
            self.assertEqual(set(names), set(originals))
        self.assertEqual(rows[0]["observed"], scene)
        self.assertIs(type(rows[0]["observed"]["future"]["nested"][1]), bool)
        self.assertIs(type(rows[0]["observed"]["future"]["nested"][2]), int)
        self.assertIs(type(rows[0]["observed"]["future"]["nested"][3]), float)
        shutil.rmtree(self.root / "thdataset")
        actual = legacy.load_legacy_trajectory(info.directory)
        self.assertEqual(actual.source, info.directory)
        self.assertEqual(actual.snapshots, expected.snapshots)
        self.assertEqual(actual.samples, expected.samples)

    def test_dataset_respects_analysis_options_and_keeps_invalid_source_clocks_unknown(self) -> None:
        self.write_scene(0, scene=self.scene(0), offset_s=0)
        self.write_scene(1, scene=self.scene(200), offset_s=2)
        self.write_scene(2, scene=self.scene(200), offset_s=2.125)
        invalid = self.write_scene(3, scene=self.scene(201))
        os.utime(invalid, ns=(0, 0))
        info = self.import_dataset()
        options = {"trim_frozen_tail": False, "teleport_distance": 250.0, "max_interval_s": 3.0}
        source = legacy.load_legacy_trajectory(self.labels, **options)
        packaged = legacy.load_legacy_trajectory(info.directory, **options)
        self.assertEqual(packaged.snapshots, source.snapshots)
        self.assertEqual(packaged.samples, source.samples)
        self.assertTrue(packaged.samples[0].usable)
        self.assertIsNone(packaged.snapshots[-1].source_mtime_ns)
        self.assertIsNone(packaged.snapshots[-1].estimated_time_s)
        self.assertIn("invalid_mtime:", packaged.snapshots[-1].clock_issue)
        self.assertIn("invalid_mtime", packaged.samples[-2].break_reasons)

    def test_dataset_annotations_are_recomputed_and_cannot_claim_actions(self) -> None:
        from training.trajectories import iter_rows

        self.write_scene(0)
        self.write_scene(1)
        info = self.import_dataset()
        original = list(iter_rows(info.directory, expected_kind="legacy"))
        forged = copy.deepcopy(original)
        forged[0]["weak_annotation"]["delta_player"] = [999, 999]
        forged[0]["next_player"] = [999, 999]
        forged[0]["continuity"]["usable_for_weak_waypoint"] = False
        self.replace_records(info.directory, forged)
        self.assertEqual(legacy.to_row(legacy.load_legacy_trajectory(info.directory).samples[0]), original[0])
        for changes in (
            {"is_action_label": True}, {"is_action_label": 0}, {"supervision": "strong"},
            {"kind": "executed_action"}, {"action": 1},
        ):
            with self.subTest(changes=changes):
                forged = copy.deepcopy(original)
                forged[0]["weak_annotation"].update(changes)
                self.replace_records(info.directory, forged)
                with self.assertRaises(legacy.LegacyValidationError):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_rejects_duplicate_or_unordered_source_ids(self) -> None:
        from training.trajectories import iter_rows

        self.write_scene(0)
        self.write_scene(1)
        info = self.import_dataset()
        original = list(iter_rows(info.directory, expected_kind="legacy"))
        for order in ((0, 0), (1, 0)):
            with self.subTest(order=order):
                rows = [copy.deepcopy(original[index]) for index in order]
                for index, row in enumerate(rows):
                    row["sample_id"] = index
                self.replace_records(info.directory, rows)
                with self.assertRaisesRegex(legacy.LegacyValidationError, "strictly increasing and unique"):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_rejects_wrong_row_field_types_unsafe_names_and_clock_metadata(self) -> None:
        from training.trajectories import iter_rows

        self.write_scene(0)
        self.write_scene(1)
        info = self.import_dataset()
        original = list(iter_rows(info.directory, expected_kind="legacy"))
        changes = (
            {"sample_id": True}, {"sample_id": 1}, {"source_id": True}, {"source_id": 0.0},
            {"schema_version": True}, {"schema": "memory"}, {"time_basis": "game_frames"},
            {"source_file": "../th10-fsl_0.json"}, {"source_file": r"..\th10-fsl_0.json"},
            {"source_file": "C:th10-fsl_0.json"}, {"source_file": "th10-fsl_1.json"},
            {"source_sha256": "no hash"}, {"scene_sha256": "g" * 64},
            {"observed": dict(self.scene(), player=[True, 400])},
            {"source_mtime_ns": True}, {"source_mtime_ns": 1.0}, {"source_mtime_ns": 0},
            {"estimated_time_s": True}, {"estimated_time_s": "yesterday"}, {"estimated_time_s": 1.0},
            {"source_mtime_ns": None}, {"clock_issue": "invalid_mtime: forged"},
            {"source_mtime_ns": None, "estimated_time_s": None, "clock_issue": False},
            {"next_source_id": True}, {"next_player": [False, 0]}, {"elapsed_s": True},
            {"elapsed_s": -1}, {"reward": 1},
        )
        for change in changes:
            with self.subTest(change=change):
                rows = copy.deepcopy(original)
                rows[0].update(change)
                self.replace_records(info.directory, rows)
                with self.assertRaises(legacy.LegacyValidationError):
                    legacy.load_legacy_trajectory(info.directory)
        for change in (
            {"teleport_suspected": 0}, {"repeated_scene": None}, {"usable_for_weak_waypoint": 1},
            {"break_reasons": [True]}, {"wall_clock_delta_s": True}, {"missing_ids": {}},
            {"missing_ids": [{"start": True, "end": 2, "count": 2}]},
        ):
            with self.subTest(continuity=change):
                rows = copy.deepcopy(original)
                rows[0]["continuity"].update(change)
                self.replace_records(info.directory, rows)
                with self.assertRaises(legacy.LegacyValidationError):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_rejects_tampered_observed_even_after_outer_hash_is_refreshed(self) -> None:
        from training.trajectories import iter_rows

        self.write_scene(0, scene=dict(self.scene(), unknown=True))
        info = self.import_dataset()
        rows = list(iter_rows(info.directory, expected_kind="legacy"))
        rows[0]["observed"]["unknown"] = 1
        self.replace_records(info.directory, rows)
        with self.assertRaisesRegex(legacy.LegacyValidationError, "canonical observed"):
            legacy.load_legacy_trajectory(info.directory)
        rows[0]["scene_sha256"] = hashlib.sha256(json.dumps(
            rows[0]["observed"], sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("ascii")).hexdigest()
        self.replace_records(info.directory, rows)
        with self.assertRaisesRegex(legacy.LegacyValidationError, "source label scene_sha256 mismatch"):
            legacy.load_legacy_trajectory(info.directory)

    def test_dataset_archive_rejects_missing_extra_duplicate_links_and_unsafe_members(self) -> None:
        path = self.write_scene(0)
        info = self.import_dataset()
        raw = path.read_bytes()
        regular = tarfile.TarInfo(path.name)
        regular.size = len(raw)
        for kind in ("missing", "extra", "duplicate", "symlink", "hardlink", "directory", "traversal", "absolute", "backslash", "concatenated"):
            with self.subTest(kind=kind):
                members = [(copy.copy(regular), raw)]
                if kind == "missing":
                    members = []
                elif kind in ("extra", "duplicate"):
                    extra = copy.copy(regular)
                    if kind == "extra":
                        extra.name = "th10-fsl_999.json"
                    members.append((extra, raw))
                elif kind in ("symlink", "hardlink", "directory"):
                    members[0][0].type = {
                        "symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "directory": tarfile.DIRTYPE,
                    }[kind]
                    members[0][0].linkname = "outside.json"
                    members[0][0].size = 0
                elif kind in ("traversal", "absolute", "backslash"):
                    members[0][0].name = {
                        "traversal": "../" + path.name, "absolute": "/" + path.name,
                        "backslash": "..\\" + path.name,
                    }[kind]
                self.replace_archive(info.directory, members)
                if kind == "concatenated":
                    hidden = io.BytesIO()
                    with tarfile.open(fileobj=hidden, mode="w|gz") as archive:
                        archive.addfile(regular, io.BytesIO(raw))
                    with (info.directory / "source-labels.tar.gz").open("ab") as stream:
                        stream.write(hidden.getvalue())
                    self.refresh_member(info.directory, "source-labels.tar.gz")
                with self.assertRaises(legacy.LegacyValidationError):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_archive_ignores_tar_mtime_but_rejects_corrupt_headers_and_gzip(self) -> None:
        path = self.write_scene(0)
        info = self.import_dataset()
        expected_ns = path.stat().st_mtime_ns
        raw = path.read_bytes()
        member = tarfile.TarInfo(path.name)
        member.size = len(raw)
        member.mtime = -123
        self.replace_archive(info.directory, [(member, raw)])
        self.assertEqual(legacy.load_legacy_trajectory(info.directory).snapshots[0].source_mtime_ns, expected_ns)
        archive = info.directory / "source-labels.tar.gz"
        valid = archive.read_bytes()
        uncompressed = gzip.decompress(valid)
        end = 512 + ((len(raw) + 511) // 512) * 512
        damaged = bytearray(uncompressed)
        damaged[end:end + 512] = b"broken header" + b"\x00" * (512 - len(b"broken header"))
        for contents in (gzip.compress(damaged, mtime=0), valid[:-4], b"not gzip"):
            with self.subTest(contents=contents[:20]):
                archive.write_bytes(contents)
                self.refresh_member(info.directory, archive.name)
                with self.assertRaisesRegex(legacy.LegacyValidationError, "cannot read source_labels"):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_archive_checks_both_raw_hash_and_parsed_scene(self) -> None:
        from training.trajectories import iter_rows

        path = self.write_scene(0)
        info = self.import_dataset()
        rows = list(iter_rows(info.directory, expected_kind="legacy"))
        original = copy.deepcopy(rows)
        for raw, expected in (
            (json.dumps(self.scene(999)).encode("utf-8"), "source label scene_sha256"),
            (b"broken JSON", "cannot read scene"),
            (b'{"player":[0,400],"player":[1,400]}', "duplicate JSON key"),
        ):
            with self.subTest(raw=raw):
                self.replace_records(info.directory, original)
                member = tarfile.TarInfo(path.name)
                member.size = len(raw)
                self.replace_archive(info.directory, [(member, raw)])
                with self.assertRaisesRegex(legacy.LegacyValidationError, "source_sha256 mismatch"):
                    legacy.load_legacy_trajectory(info.directory)
                rows = copy.deepcopy(original)
                rows[0]["source_sha256"] = hashlib.sha256(raw).hexdigest()
                self.replace_records(info.directory, rows)
                with self.assertRaisesRegex(legacy.LegacyValidationError, expected):
                    legacy.load_legacy_trajectory(info.directory)

    def test_dataset_requires_source_archive_and_preserves_kind_boundary(self) -> None:
        from training.trajectories import open_trajectory_text

        self.write_scene(0)
        info = self.import_dataset()
        with self.assertRaisesRegex(ValueError, "expected memory dataset"):
            with open_trajectory_text(info.directory, expected_kind="memory"):
                self.fail("legacy dataset was opened as memory")
        manifest_path = info.directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        archive = next(item for item in manifest["files"] if item["role"] == "source_labels")
        archive["role"] = "analysis"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(legacy.LegacyValidationError, "exactly one source_labels"):
            legacy.load_legacy_trajectory(info.directory)

    def test_dataset_metadata_cannot_replace_provenance_and_is_never_training_authority(self) -> None:
        self.write_scene(0)
        for field, value in (
            ("source_directory", "fake"), ("source_labels", "outside.tar.gz"),
            ("time_basis", "game_frames"), ("raw_samples", 0),
            ("training_eligible", True), ("analysis_heuristics", {}), ("supervision", "actions"),
        ):
            with self.subTest(field=field):
                output = self.root / field
                with self.assertRaisesRegex(ValueError, "protected source fields"):
                    legacy.import_legacy_dataset(
                        self.labels, output, producer={"kind": "legacy", "name": "fixture"},
                        metadata={field: value},
                    )
                self.assertFalse(output.exists())
        info = self.import_dataset()
        manifest_path = info.directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["metadata"].update(source_directory="Z:/missing", training_eligible=True, supervision="actions")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        trajectory = legacy.load_legacy_trajectory(info.directory)
        self.assertEqual(trajectory.source, info.directory)
        self.assertIsNone(legacy.to_row(trajectory.samples[0])["weak_annotation"])
        manifest["capabilities"]["supervised_training"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(legacy.LegacyValidationError, "capability"):
            legacy.load_legacy_trajectory(info.directory)

    def test_dataset_import_rejects_source_content_or_clock_drift_before_archiving(self) -> None:
        path = self.write_scene(0)
        raw = path.read_bytes()
        ns = path.stat().st_mtime_ns
        original_read = legacy._read_label_bytes
        for kind in ("bytes", "mtime"):
            with self.subTest(kind=kind):
                path.write_bytes(raw)
                os.utime(path, ns=(ns, ns))
                reads = 0

                def drifting_read(current: Path) -> tuple[bytes, os.stat_result]:
                    nonlocal reads
                    reads += 1
                    if reads == 2:
                        if kind == "bytes":
                            path.write_bytes(json.dumps(self.scene(999)).encode("utf-8"))
                        changed_ns = ns if kind == "bytes" else ns + 125_000_000
                        os.utime(path, ns=(changed_ns, changed_ns))
                    return original_read(current)

                output = self.root / kind
                with mock.patch.object(legacy, "_read_label_bytes", drifting_read):
                    with self.assertRaisesRegex(legacy.LegacyValidationError, "source changed"):
                        self.import_dataset(kind)
                self.assertFalse(output.exists())

    def test_dataset_import_detects_late_source_changes_and_attachment_hash_failures(self) -> None:
        from training.trajectories import DatasetWriter

        path = self.write_scene(0)
        raw, ns = path.read_bytes(), path.stat().st_mtime_ns
        original_add = DatasetWriter.add_attachment
        for kind in ("late_bytes", "added_label", "hash_failure"):
            with self.subTest(kind=kind):
                path.write_bytes(raw)
                os.utime(path, ns=(ns, ns))
                added = self.labels / "th10-fsl_1.json"

                def fail_or_change(writer: DatasetWriter, name: str, *, role: str) -> None:
                    if kind == "hash_failure" and role == "source_labels":
                        raise ValueError("attachment hash failed")
                    original_add(writer, name, role=role)
                    if role == "analysis":
                        if kind == "late_bytes":
                            path.write_bytes(b"changed after archive")
                        elif kind == "added_label":
                            added.write_bytes(raw)

                with mock.patch.object(DatasetWriter, "add_attachment", fail_or_change):
                    with self.assertRaisesRegex(ValueError, "source.*changed|attachment hash failed"):
                        self.import_dataset(kind)
                self.assertFalse((self.root / kind).exists())
                added.unlink(missing_ok=True)

    def test_dataset_import_refuses_existing_output_and_label_directory_destinations(self) -> None:
        self.write_scene(0)
        info = self.import_dataset()
        before = {path.name: path.read_bytes() for path in info.directory.iterdir()}
        with self.assertRaises(FileExistsError):
            self.import_dataset()
        self.assertEqual(before, {path.name: path.read_bytes() for path in info.directory.iterdir()})
        with self.assertRaisesRegex(ValueError, "outside the source"):
            legacy.import_legacy_dataset(
                self.labels, self.labels / "dataset", producer={"kind": "legacy", "name": "fixture"},
            )
        self.assertFalse((self.labels / "dataset").exists())
        with self.assertRaisesRegex(legacy.LegacyValidationError, "original source labels"):
            legacy.import_legacy_dataset(
                info.directory, self.root / "copy", producer={"kind": "legacy", "name": "fixture"},
            )
        self.assertFalse((self.root / "copy").exists())

    def test_invalid_source_cli_fails_before_creating_output(self) -> None:
        path = self.write_scene(0)
        path.write_text("broken", encoding="utf-8")
        output = self.root / "runs" / "trajectory.jsonl"
        stderr, stdout = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as error:
                legacy.main(["--source", str(self.labels), "--out", str(output)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn(str(path), stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")
        self.assertFalse(output.parent.exists())


if __name__ == "__main__":
    unittest.main()
