"""Coverage fixtures exercise only JSON files and never attach to a game."""

import contextlib
import copy
import gzip
import io
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from training import coverage
from training.legacy import import_legacy_dataset, load_legacy_trajectory


class CoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "legacy"
        self.labels = self.source / "thdataset" / "label"
        self.labels.mkdir(parents=True)
        self.demo = self.root / "demo.jsonl"
        self.output = self.root / "reports" / "coverage.json"

    def scene(
        self, x: float = 0.0, y: float = 400.0, *, bullets: int = 1,
        enemies: int = 0, lasers: int = 0, resources: int = 0,
    ) -> dict[str, object]:
        return {
            "player": [x, y], "enemies": [[1, 2, 3, 4] for _ in range(enemies)],
            "enemy_bullets": [[5, 6, 7, 8] for _ in range(bullets)],
            "enemy_laser": [[9, 10, 11, 12, 0.5] for _ in range(lasers)],
            "resources": [[13, 14] for _ in range(resources)],
        }

    def write_scene(self, source_id: int, scene: dict[str, object]) -> Path:
        path = self.labels / f"capture_{source_id}.json"
        path.write_text(json.dumps(scene), encoding="utf-8")
        timestamp = 1_720_000_000_000_000_000 + source_id * 125_000_000
        os.utime(path, ns=(timestamp, timestamp))
        return path

    def row(self, scene: dict[str, object]) -> dict[str, object]:
        observation = {"player": dict(zip(("x", "y"), scene["player"]))}
        for legacy_key, demo_key, fields in (
            ("enemies", "enemies", ("x", "y", "width", "height")),
            ("enemy_bullets", "enemy_bullets", ("x", "y", "width", "height")),
            ("enemy_laser", "enemy_lasers", ("x", "y", "width", "height", "radian")),
            ("resources", "resources", ("x", "y")),
        ):
            observation[demo_key] = [dict(zip(fields, entity)) for entity in scene[legacy_key]]
        return {"schema_version": 2, "observation": observation}

    def write_rows(self, rows: list[dict[str, object]]) -> None:
        self.demo.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def report(self, baseline: bool = True) -> dict[str, object]:
        return coverage.build_coverage_report(
            load_legacy_trajectory(self.source), self.demo if baseline else None,
        )

    def test_identical_common_geometry_uses_same_bins_without_velocity(self) -> None:
        scene = self.scene(-25, 240, bullets=17, enemies=2, lasers=1, resources=3)
        self.write_scene(0, scene)
        row = self.row(scene)
        row["future_metadata"] = {"version": 99}
        row["observation"].update(score=123, lives=2, power=100, game_over=False, extra="allowed")
        row["observation"]["player"]["extra"] = "allowed"
        row["observation"]["enemy_bullets"][0]["extra"] = True
        row["next_observation"] = self.row(self.scene(180, 20, bullets=129))["observation"]
        row["action"] = 999
        self.write_rows([row])

        report = self.report()

        self.assertEqual(report["status"], "compared")
        self.assertEqual(report["legacy"]["bins"], report["demonstrations"]["bins"])
        self.assertEqual(report["legacy"]["bins"], [{
            "player_x_bin": 3, "player_y_bin": 5, "bullet_count_bin": "17-64", "samples": 1,
        }])
        self.assertEqual(report["demonstrations"]["samples"], 1)
        self.assertEqual(report["comparison"]["occupied_bin_coverage"], 1.0)
        self.assertEqual(report["comparison"]["count_weighted_coverage"], 1.0)
        self.assertEqual(report["comparison"]["legacy_only_bins"], [])
        self.assertEqual(report["legacy"]["missing_bullet_velocity_entities"], 17)
        self.assertEqual(report["demonstrations"]["missing_bullet_velocity_entities"], 17)

    def test_no_baseline_is_unknown_instead_of_zero_coverage(self) -> None:
        self.write_scene(0, self.scene())
        report = self.report(baseline=False)

        self.assertEqual(report["status"], "no_baseline")
        self.assertIsNone(report["demonstrations"])
        self.assertEqual(report["comparison"]["legacy_occupied_bins"], 1)
        for key in (
            "demo_occupied_bins", "covered_legacy_bins", "occupied_bin_coverage",
            "covered_legacy_samples", "count_weighted_coverage", "legacy_only_bins",
        ):
            self.assertIsNone(report["comparison"][key], key)
        interpretation = report["interpretation"]
        for key in ("is_safety_metric", "is_policy_skill_metric", "used_for_gradient", "used_for_curriculum_gate"):
            self.assertFalse(interpretation[key], key)
        self.assertEqual(interpretation["legacy_training_sampling_weight"], 0)
        json.dumps(report, allow_nan=False)

    def test_occupied_fraction_and_legacy_count_weighting_are_distinct(self) -> None:
        for source_id, x in enumerate((-190, -189, -188, 100)):
            self.write_scene(source_id, self.scene(x))
        self.write_rows([self.row(self.scene(-190)), self.row(self.scene(-190))])

        comparison = self.report()["comparison"]

        self.assertEqual(comparison["legacy_occupied_bins"], 2)
        self.assertEqual(comparison["demo_occupied_bins"], 1)
        self.assertEqual(comparison["covered_legacy_bins"], 1)
        self.assertEqual(comparison["occupied_bin_coverage"], 0.5)
        self.assertEqual(comparison["covered_legacy_samples"], 3)
        self.assertEqual(comparison["count_weighted_coverage"], 0.75)
        self.assertEqual(comparison["legacy_only_bins"], [{
            "player_x_bin": 6, "player_y_bin": 8, "bullet_count_bin": "1-16", "samples": 1,
        }])

    def test_frozen_tail_filter_and_continuity_audit_are_preserved(self) -> None:
        self.write_scene(0, self.scene(-100))
        self.write_scene(1, self.scene(-99))
        for source_id in (3, 4, 5, 6):
            self.write_scene(source_id, self.scene(100))
        self.write_rows([self.row(self.scene(-100))])
        trajectory = load_legacy_trajectory(self.labels)

        report = coverage.build_coverage_report(trajectory, self.demo)
        legacy = report["legacy"]

        self.assertEqual(legacy["raw_samples"], 6)
        self.assertEqual(legacy["retained_samples"], 3)
        self.assertEqual(legacy["samples"], 3)
        self.assertEqual(legacy["filtered_tail_samples"], 3)
        self.assertEqual(sum(row["samples"] for row in legacy["bins"]), 3)
        self.assertEqual(legacy["continuous_intervals"], [{
            "start_source_id": 0, "end_source_id": 1, "sample_count": 2, "estimated_duration_s": 0.125,
        }])
        self.assertEqual(legacy["break_reason_counts"], {
            "missing_ids": 1, "teleport_suspected": 1, "trimmed_frozen_tail": 1,
        })
        self.assertEqual(legacy["usable_transition_count"], 1)
        self.assertEqual(report["comparison"]["count_weighted_coverage"], 2 / 3)

    def test_unknown_non_geometry_fields_do_not_change_bins_or_get_filled(self) -> None:
        scene = self.scene()
        path = self.write_scene(0, scene)
        original = path.read_bytes()
        row = self.row(scene)
        self.write_rows([row])
        missing = self.report()
        altered = copy.deepcopy(row)
        altered.update(action={"unknown": True}, extra=None)
        altered["observation"].update(score=-9, lives="unknown", power=None)
        altered["observation"]["enemy_bullets"][0].update(dx=120, dy=-100)
        self.write_rows([altered])

        changed = self.report()

        self.assertEqual(missing["comparison"], changed["comparison"])
        self.assertEqual(missing["demonstrations"]["bins"], changed["demonstrations"]["bins"])
        self.assertEqual(missing["legacy"]["missing_field_samples"], dict.fromkeys(("score", "lives", "power", "action"), 1))
        self.assertEqual(missing["demonstrations"]["missing_field_samples"], missing["legacy"]["missing_field_samples"])
        self.assertEqual(changed["demonstrations"]["missing_field_samples"], {"score": 0, "lives": 0, "power": 1, "action": 0})
        self.assertEqual(changed["demonstrations"]["missing_bullet_velocity_entities"], 0)
        self.assertEqual(missing["demonstrations"]["missing_bullet_velocity_entities"], 1)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(row, self.row(scene))

    def test_count_band_boundaries_and_reference_caps_never_truncate(self) -> None:
        bullet_counts = (0, 1, 16, 17, 64, 65, 128, 129)
        rows = []
        for index, count in enumerate(bullet_counts):
            scene = self.scene(0.0, 400.0, bullets=count, enemies=17, lasers=9, resources=17)
            scene["capture_id"] = index
            self.write_scene(index, scene)
            rows.append(self.row(scene))
        self.write_rows(rows)

        report = self.report()

        for source in (report["legacy"], report["demonstrations"]):
            bullets = source["entities"]["enemy_bullets"]
            self.assertEqual(bullets["count_bands"], {"0": 1, "1-16": 2, "17-64": 2, "65-128": 2, ">128": 1})
            self.assertEqual(bullets["total"], sum(bullet_counts))
            self.assertEqual(bullets["max"], 129)
            self.assertEqual(bullets["over_capacity_samples"], 3)
            self.assertEqual(bullets["over_capacity_sample_fraction"], 3 / 8)
            self.assertEqual(bullets["reference_excess_entities"], 130)
            for key in ("enemies", "enemy_laser", "resources"):
                self.assertEqual(source["entities"][key]["over_capacity_samples"], 8)
            self.assertEqual(source["occupied_bins"], 5)

    def test_grid_boundaries_and_finite_out_of_field_players(self) -> None:
        players = ((-200, 0), (-150, 48), (200, 480), (-1e300, -10), (1e300, 500))
        for index, (x, y) in enumerate(players):
            self.write_scene(index, self.scene(x, y, bullets=0))
        report = self.report(baseline=False)

        self.assertEqual(report["legacy"]["out_of_field_player_samples"], 2)
        self.assertEqual(report["legacy"]["bins"], [
            {"player_x_bin": 0, "player_y_bin": 0, "bullet_count_bin": "0", "samples": 2},
            {"player_x_bin": 1, "player_y_bin": 1, "bullet_count_bin": "0", "samples": 1},
            {"player_x_bin": 7, "player_y_bin": 9, "bullet_count_bin": "0", "samples": 2},
        ])

    def test_demo_schema_and_required_geometry_fail_with_line_location(self) -> None:
        self.write_scene(0, self.scene())
        base = self.row(self.scene(lasers=1))
        cases = []
        for version in (None, 1, 3, 2.0, True):
            cases.append((dict(base, schema_version=version), "schema_version 2"))
        for key in ("player", "enemies", "enemy_bullets", "enemy_lasers", "resources"):
            row = copy.deepcopy(base)
            row["observation"].pop(key)
            cases.append((row, f"missing.*{key}"))
        for field, value in (("x", math.inf), ("y", True), ("x", "0"), ("x", 10**400)):
            row = copy.deepcopy(base)
            row["observation"]["player"][field] = value
            cases.append((row, "finite|non-finite"))
        for mutation, expected in (
            ({"width": -1}, "nonnegative"), ({"radian": None}, "finite"),
        ):
            row = copy.deepcopy(base)
            row["observation"]["enemy_lasers"][0].update(mutation)
            cases.append((row, expected))
        row = copy.deepcopy(base)
        row["observation"]["enemy_bullets"][0].pop("height")
        cases.append((row, "missing.*height"))
        row = copy.deepcopy(base)
        row["observation"]["enemies"] = None
        cases.append((row, "expected an array"))
        for row, expected in cases:
            with self.subTest(expected=expected, row=row):
                self.write_rows([base, row])
                with self.assertRaisesRegex(ValueError, f"demo.jsonl:2:.*{expected}"):
                    self.report()

    def test_malformed_empty_duplicate_and_nonfinite_demo_json_are_rejected(self) -> None:
        self.write_scene(0, self.scene())
        for text, expected in (
            ("", "no demonstration"), ("\n", "demo.jsonl:1:"), ("[]\n", "schema_version 2"),
            ('{"schema_version":2,"schema_version":2}\n', "duplicate JSON"),
            ('{"schema_version":2,"observation":NaN}\n', "non-finite"),
            ('{"schema_version":2,}\n', "demo.jsonl:1:"),
        ):
            with self.subTest(text=text):
                self.demo.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    self.report()

    def test_invalid_input_does_not_create_output_or_parent_directories(self) -> None:
        self.write_scene(0, self.scene())
        self.write_rows([{"schema_version": 1}])
        with self.assertRaisesRegex(ValueError, "schema_version 2"):
            coverage.write_coverage_report(self.source, self.output, demonstrations=self.demo)
        self.assertFalse(self.output.parent.exists())
        self.write_rows([self.row(self.scene())])
        (self.labels / "capture_0.json").write_text('{"player": []}', encoding="utf-8")
        with self.assertRaises(ValueError):
            coverage.write_coverage_report(self.source, self.output, demonstrations=self.demo)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            coverage.write_coverage_report(self.root / "missing", self.output)

    def test_exclusive_output_cannot_overwrite_inputs_or_write_in_dataset(self) -> None:
        label = self.write_scene(0, self.scene())
        self.write_rows([self.row(self.scene())])
        original_label, original_demo = label.read_bytes(), self.demo.read_bytes()
        for output in (label, self.labels / "new.json", self.source / "new.json", self.source / "thdataset" / "image" / "new.json"):
            with self.subTest(output=output):
                with self.assertRaisesRegex(ValueError, "outside the legacy source"):
                    coverage.write_coverage_report(self.labels, output, demonstrations=self.demo)
        with self.assertRaisesRegex(ValueError, "demonstration input"):
            coverage.write_coverage_report(self.source, self.demo, demonstrations=self.demo)
        self.output.parent.mkdir()
        self.output.write_text("existing report", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            coverage.write_coverage_report(self.source, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing report")
        self.assertEqual(label.read_bytes(), original_label)
        self.assertEqual(self.demo.read_bytes(), original_demo)
        self.assertFalse((self.source / "thdataset" / "image").exists())

    def test_successful_writer_round_trips_and_reads_no_images(self) -> None:
        self.write_scene(0, self.scene())
        self.write_rows([self.row(self.scene())])
        image = self.source / "thdataset" / "image" / "capture_0.png"
        image.parent.mkdir()
        image.write_bytes(b"not a decodable image")
        original_open, original_iterdir = Path.open, Path.iterdir

        def guarded_open(path: Path, *args: object, **kwargs: object) -> object:
            self.assertNotEqual(path, image)
            return original_open(path, *args, **kwargs)

        def guarded_iterdir(path: Path) -> object:
            self.assertEqual(path, self.labels)
            return original_iterdir(path)

        with mock.patch.object(Path, "open", guarded_open), mock.patch.object(Path, "iterdir", guarded_iterdir):
            report = coverage.write_coverage_report(self.source, self.output, demonstrations=self.demo)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), report)
        with self.assertRaises(FileExistsError):
            coverage.write_coverage_report(self.source, self.output, demonstrations=self.demo)

    def test_flush_failure_removes_our_output_and_exclusive_race_preserves_other_file(self) -> None:
        self.write_scene(0, self.scene())
        original_open = Path.open

        @contextlib.contextmanager
        def failing_close(path: Path, *args: object, **kwargs: object) -> object:
            with original_open(path, *args, **kwargs) as stream:
                yield stream
            raise OSError("output flush failed")

        def guarded_open(path: Path, *args: object, **kwargs: object) -> object:
            if path == self.output:
                return failing_close(path, *args, **kwargs)
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", guarded_open):
            with self.assertRaisesRegex(OSError, "output flush failed"):
                coverage.write_coverage_report(self.source, self.output)
        self.assertFalse(self.output.exists())

        def competing_open(path: Path, *args: object, **kwargs: object) -> object:
            if path == self.output:
                with original_open(path, "w", encoding="utf-8") as stream:
                    stream.write("another writer")
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", competing_open):
            with self.assertRaises(FileExistsError):
                coverage.write_coverage_report(self.source, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "another writer")

    def test_cli_with_and_without_baseline_and_invalid_input(self) -> None:
        self.write_scene(0, self.scene())
        self.write_rows([self.row(self.scene())])
        for baseline, status in ((False, "no_baseline"), (True, "compared")):
            output = self.root / f"cli-{baseline}.json"
            arguments = ["--legacy", str(self.source), "--out", str(output)]
            if baseline:
                arguments.extend(("--demonstrations", str(self.demo)))
            completed = subprocess.run(
                [sys.executable, "-m", "training.coverage", *arguments],
                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(completed.stdout)["status"], status)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], status)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            coverage.main(["--legacy", str(self.source), "--out", str(output)])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("refusing to overwrite", stderr.getvalue())

    def test_memory_dataset_and_bare_gzip_keep_the_same_geometry_diagnostics(self) -> None:
        from training.trajectories import DatasetWriter

        scene = self.scene(-25, 240, bullets=17, enemies=2, lasers=1, resources=3)
        self.write_scene(0, scene)
        rows = [self.row(scene), self.row(self.scene(100, 20, bullets=129))]
        rows[0]["future_metadata"] = {"unknown": [True, None]}
        self.write_rows(rows)
        expected = self.report()
        compressed = self.root / "demo.jsonl.gz"
        compressed.write_bytes(gzip.compress(self.demo.read_bytes(), mtime=0))
        dataset = self.root / "memory-dataset"
        with DatasetWriter(dataset, kind="memory", producer={"kind": "script", "name": "fixture"}) as writer:
            for row in rows:
                writer.write(row)
        for baseline in (compressed, dataset):
            with self.subTest(baseline=baseline):
                actual = coverage.build_coverage_report(load_legacy_trajectory(self.source), baseline)
                actual["demonstrations"].pop("path")
                comparable = copy.deepcopy(expected)
                comparable["demonstrations"].pop("path")
                self.assertEqual(actual, comparable)
        with self.assertRaisesRegex(ValueError, "demonstration input"):
            coverage.write_coverage_report(self.source, dataset / "coverage.json", demonstrations=dataset)
        self.assertFalse((dataset / "coverage.json").exists())

    def test_packaged_legacy_coverage_survives_removal_of_original_source(self) -> None:
        for source_id, x in enumerate((0, 1, 2, 2, 2)):
            self.write_scene(source_id, self.scene(x))
        self.write_rows([self.row(self.scene())])
        expected = coverage.build_coverage_report(load_legacy_trajectory(self.source), self.demo)
        package = self.root / "legacy-dataset"
        import_legacy_dataset(self.source, package, producer={"kind": "legacy", "name": "fixture"})
        shutil.rmtree(self.source)
        actual = coverage.write_coverage_report(package, self.output, demonstrations=self.demo)
        self.assertEqual(actual["legacy"]["raw_samples"], 5)
        self.assertEqual(actual["legacy"]["retained_samples"], 3)
        self.assertEqual(actual["legacy"]["filtered_tail_samples"], 2)
        self.assertEqual(actual["legacy"].pop("source_directory"), str(package))
        expected["legacy"].pop("source_directory")
        self.assertEqual(actual, expected)
        self.assertTrue(self.output.is_file())

    def test_legacy_packages_and_rows_cannot_be_used_as_memory_demonstrations(self) -> None:
        from training.legacy import to_row
        from training.trajectories import iter_rows

        self.write_scene(0, self.scene())
        package = self.root / "legacy-dataset"
        import_legacy_dataset(self.source, package, producer={"kind": "legacy", "name": "fixture"})
        bare = self.root / "legacy.jsonl.gz"
        row = to_row(load_legacy_trajectory(self.source).samples[0])
        bare.write_bytes(gzip.compress((json.dumps(row) + "\n").encode("utf-8"), mtime=0))
        for baseline in (package, bare):
            with self.subTest(baseline=baseline):
                with self.assertRaisesRegex(ValueError, "expected memory|schema_version 2"):
                    coverage.build_coverage_report(load_legacy_trajectory(self.source), baseline)
                with self.assertRaises(ValueError):
                    list(iter_rows(baseline, expected_kind="memory"))
        forged = self.row(self.scene())
        forged["schema"] = "auto_th10.legacy_trajectory"
        self.write_rows([forged])
        with self.assertRaisesRegex(ValueError, "schema_version 2"):
            self.report()

    def test_compressed_demo_keeps_duplicate_key_and_line_location_validation(self) -> None:
        self.write_scene(0, self.scene())
        first = json.dumps(self.row(self.scene())) + "\n"
        compressed = self.root / "demo.jsonl.gz"
        compressed.write_bytes(gzip.compress(
            (first + '{"schema_version":2,"schema_version":2}\n').encode("utf-8"), mtime=0,
        ))
        with self.assertRaisesRegex(ValueError, r"demo.jsonl.gz:2:.*duplicate JSON"):
            coverage.build_coverage_report(load_legacy_trajectory(self.source), compressed)

    def test_dataset_coverage_runs_in_a_fresh_process_without_training_imports(self) -> None:
        from training.trajectories import DatasetWriter

        self.write_scene(0, self.scene())
        package, memory = self.root / "legacy-dataset", self.root / "memory-dataset"
        import_legacy_dataset(self.source, package, producer={"kind": "legacy", "name": "fixture"})
        with DatasetWriter(memory, kind="memory", producer={"kind": "script", "name": "fixture"}) as writer:
            writer.write(self.row(self.scene()))
        shutil.rmtree(self.source)
        code = (
            "import sys; from pathlib import Path; from training.coverage import write_coverage_report; "
            "report = write_coverage_report(Path(sys.argv[1]), Path(sys.argv[2]), demonstrations=Path(sys.argv[3])); "
            "assert report['comparison']['count_weighted_coverage'] == 1.0; "
            "assert not any(name in sys.modules for name in "
            "('auto_th10', 'numpy', 'torch', 'training.demonstrations', 'training.rl'))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code, str(package), str(self.output), str(memory)],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8"))["status"], "compared")

    def test_module_does_not_import_game_encoder_or_training_stack(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-c", "import sys; import training.coverage; assert not any(name in sys.modules for name in ('auto_th10', 'numpy', 'torch', 'training.demonstrations', 'training.rl'))"],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
