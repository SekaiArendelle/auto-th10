import contextlib
from dataclasses import replace
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from auto_th10 import Action, NotInStage, Point
from fakes import FakeSession, make_bullet, make_enemy, make_environment, make_laser, make_snapshot, observe
from training import collect, evaluate
from training.dataset import SCHEMA_VERSION, to_row
from training.loop import EpisodeResult, Step


class EvaluateTests(unittest.TestCase):
    def test_the_documented_defaults_are_the_real_ones(self) -> None:
        args = evaluate.build_parser().parse_args([])

        self.assertEqual(args.policy, "evasive")
        self.assertEqual(args.episodes, 1)
        self.assertIsNone(args.max_steps)

    def test_the_json_report_is_one_object_per_episode_plus_a_summary(self) -> None:
        results = [
            EpisodeResult(episode=0, steps=10, frames=10, score=100, total_reward=100.0, ending="game_over"),
            EpisodeResult(episode=1, steps=20, frames=20, score=300, total_reward=300.0, ending="game_over"),
        ]
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            evaluate.report(results, as_json=True)

        lines = [json.loads(line) for line in buffer.getvalue().splitlines()]
        self.assertEqual(lines[0]["score"], 100)
        self.assertEqual(lines[-1], {"episodes": 2, "best": 300, "mean": 200.0})

    def test_the_text_report_names_the_ending(self) -> None:
        results = [
            EpisodeResult(episode=0, steps=1, frames=1, score=0, total_reward=0.0, ending="step_limit")
        ]
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            evaluate.report(results, as_json=False)

        self.assertIn("step_limit", buffer.getvalue())

    def test_a_runtime_refusal_keeps_its_traceback_and_closes_the_env(self) -> None:
        env = mock.MagicMock()
        env.__enter__.return_value = env

        with (
            mock.patch.object(evaluate, "Th10Env", return_value=env),
            mock.patch.object(
                evaluate,
                "run_episodes",
                side_effect=NotInStage("lost stage"),
            ),
            self.assertRaisesRegex(NotInStage, "lost stage"),
        ):
            evaluate.main([])

        env.__exit__.assert_called_once()


class CollectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.step = Step(
            episode=0,
            index=3,
            observation=observe(
                make_snapshot(
                    score=42,
                    power=100,
                    lives=2,
                    player=(10.0, 20.0),
                    enemy_bullets=(make_bullet(1.0, 2.0),),
                )
            ),
            action=Action.SHOOT,
            reward=2.0,
            next_observation=observe(make_snapshot(score=44, player=(11.0, 21.0))),
            terminated=False,
        )

    def test_the_row_carries_both_sides_of_the_transition(self) -> None:
        row = to_row(self.step)

        self.assertEqual(row["schema_version"], 2)
        self.assertEqual(SCHEMA_VERSION, 2)
        self.assertEqual(row["frames"], 1)
        self.assertEqual(row["observation"]["score"], 42)
        self.assertEqual(row["observation"]["player"], {"x": 10.0, "y": 20.0})
        self.assertEqual(row["next_observation"]["score"], 44)
        self.assertEqual(row["action"], int(Action.SHOOT))
        self.assertEqual(row["reward"], 2.0)

    def test_the_row_carries_every_snapshot_object_field(self) -> None:
        step = Step(
            episode=0,
            index=0,
            observation=observe(
                make_snapshot(
                    enemies=(make_enemy(3.0, 4.0, size=24.0),),
                    enemy_bullets=(make_bullet(5.0, 6.0, size=8.0, dx=1.0, dy=2.0),),
                    enemy_lasers=(make_laser(7.0, 8.0, size=10.0, radian=0.5),),
                    resources=(Point(9.0, 10.0),),
                )
            ),
            action=Action.NONE,
            reward=0.0,
            next_observation=observe(make_snapshot()),
            terminated=False,
        )

        snapshot = to_row(step)["observation"]

        self.assertEqual(snapshot["enemies"][0], {"x": 3.0, "y": 4.0, "width": 24.0, "height": 24.0})
        self.assertEqual(
            snapshot["enemy_bullets"][0],
            {"x": 5.0, "y": 6.0, "width": 8.0, "height": 8.0, "dx": 1.0, "dy": 2.0},
        )
        self.assertEqual(
            snapshot["enemy_lasers"][0],
            {"x": 7.0, "y": 8.0, "width": 10.0, "height": 10.0, "radian": 0.5},
        )
        self.assertEqual(snapshot["resources"], [{"x": 9.0, "y": 10.0}])

    def test_datasets_land_under_data_trajectories_by_default(self) -> None:
        args = collect.build_parser().parse_args([])

        self.assertIsNone(args.out)
        self.assertIsNone(args.dataset)
        self.assertIsNone(args.max_steps)
        self.assertEqual(collect.DEFAULT_DIRECTORY, pathlib.Path("data/trajectories"))

    def test_dataset_and_old_out_are_mutually_exclusive(self) -> None:
        args = collect.build_parser().parse_args(["--dataset", "new-dataset"])
        self.assertEqual(args.dataset, pathlib.Path("new-dataset"))
        self.assertIsNone(args.out)
        with (
            mock.patch.object(collect, "Th10Env") as environment,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            collect.main(["--dataset", "new-dataset", "--out", "old.jsonl"])
        environment.assert_not_called()

    def test_default_package_preserves_rows_counts_and_script_metadata(self) -> None:
        from training.demonstrations import load_demonstrations_with_summary
        from training.rl.features import FeatureSpec
        from training.trajectories import open_dataset, open_trajectory_text

        env = make_environment(FakeSession(snapshots=(make_snapshot(),)))
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            output = root / "20300102-030405-fixed"
            with (
                mock.patch.object(collect, "DEFAULT_DIRECTORY", root),
                mock.patch.object(collect.time, "strftime", return_value="20300102-030405"),
                mock.patch.object(collect, "Th10Env", return_value=env),
                contextlib.redirect_stdout(io.StringIO()) as report,
            ):
                self.assertEqual(collect.main(["--policy", "fixed", "--max-steps", "2"]), 0)
            info = open_dataset(output, expected_kind="memory")
            self.assertEqual(info.record_count, 2)
            self.assertEqual(info.manifest["producer"], {"kind": "script", "name": "fixed"})
            metadata = info.manifest["metadata"]
            self.assertEqual(metadata["episodes"], 1)
            self.assertEqual(metadata["max_steps"], 2)
            self.assertEqual(metadata["policy_parameters"], {"actions": [int(Action.SHOOT)], "frames_per_action": 30})
            self.assertRegex(metadata["source_sha256"], r"^[0-9a-f]{64}$")
            with open_trajectory_text(output, expected_kind="memory") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual([row["schema_version"] for row in rows], [2, 2])
            self.assertEqual([row["step"] for row in rows], [0, 1])
            _, summary = load_demonstrations_with_summary(output, feature_spec=FeatureSpec())
            self.assertEqual(summary.incomplete_episodes, (0,))
            self.assertIn(f"wrote 2 step(s) to {output}", report.getvalue())
            self.assertIn("incomplete episode(s): [0]", report.getvalue())
            self.assertEqual(list(root.glob("*.jsonl")), [])

    def test_explicit_dataset_records_complete_episode(self) -> None:
        from training.demonstrations import load_demonstrations_with_summary
        from training.rl.features import FeatureSpec

        env = make_environment(FakeSession(snapshots=(make_snapshot(), make_snapshot(lives=-1, game_over=True))))
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "chosen"
            with mock.patch.object(collect, "Th10Env", return_value=env), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(collect.main(["--policy", "fixed", "--dataset", str(output)]), 0)
            _, summary = load_demonstrations_with_summary(output, feature_spec=FeatureSpec())
            self.assertEqual(summary.completed_episodes, 1)
            self.assertEqual(summary.incomplete_episodes, ())

    def test_existing_dataset_directory_or_file_is_refused_before_game(self) -> None:
        for existing in ("directory", "file"):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / "occupied"
                if existing == "directory":
                    output.mkdir()
                    sentinel = output / "sentinel"
                else:
                    sentinel = output
                sentinel.write_bytes(b"original")
                with (
                    mock.patch.object(collect, "Th10Env") as environment,
                    self.assertRaises(FileExistsError),
                ):
                    collect.main(["--dataset", str(output)])
                environment.assert_not_called()
                self.assertEqual(sentinel.read_bytes(), b"original")

    def test_failed_package_collection_keeps_error_and_closes_environment(self) -> None:
        env = mock.MagicMock()
        env.__enter__.return_value = env
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "failed"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                mock.patch.object(collect, "run_episodes", side_effect=NotInStage("lost stage")),
                self.assertRaisesRegex(NotInStage, "lost stage"),
            ):
                collect.main(["--dataset", str(output)])
            self.assertFalse(output.exists())
        env.__exit__.assert_called_once()

    def test_zero_frame_terminal_is_serialized_without_a_minimum(self) -> None:
        terminal = replace(self.step, terminated=True, frames=0)

        self.assertEqual(to_row(terminal)["frames"], 0)

    def test_default_collection_records_the_full_episode(self) -> None:
        from training.demonstrations import load_demonstrations_with_summary
        from training.rl.features import FeatureSpec

        env = make_environment(FakeSession(snapshots=(
            make_snapshot(), make_snapshot(score=1),
            make_snapshot(score=2), make_snapshot(lives=-1, game_over=True),
        )))
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "complete.jsonl"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                contextlib.redirect_stdout(io.StringIO()) as report,
            ):
                self.assertEqual(collect.main(["--policy", "fixed", "--out", str(output)]), 0)
            _, summary = load_demonstrations_with_summary(output, feature_spec=FeatureSpec())
            self.assertEqual(summary.transitions, 3)
            self.assertEqual(summary.completed_episodes, 1)
            self.assertEqual(summary.incomplete_episodes, ())
            self.assertNotIn("incomplete episode", report.getvalue())

    def test_optional_limit_reports_an_incomplete_usable_prefix(self) -> None:
        from training.demonstrations import load_demonstrations_with_summary
        from training.rl.features import FeatureSpec

        env = make_environment(FakeSession(snapshots=(make_snapshot(),)))
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "prefix.jsonl"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                contextlib.redirect_stdout(io.StringIO()) as report,
            ):
                collect.main(["--policy", "fixed", "--max-steps", "2", "--out", str(output)])
            _, summary = load_demonstrations_with_summary(output, feature_spec=FeatureSpec())
            self.assertEqual(summary.transitions, 2)
            self.assertEqual(summary.incomplete_episodes, (0,))
            self.assertIn("incomplete episode(s): [0]", report.getvalue())

    def test_existing_output_is_refused_before_opening_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "existing.jsonl"
            output.write_bytes(b"original teacher data\n")
            with (
                mock.patch.object(collect, "Th10Env") as environment,
                self.assertRaises(FileExistsError),
            ):
                collect.main(["--out", str(output)])
            environment.assert_not_called()
            self.assertEqual(output.read_bytes(), b"original teacher data\n")

    def test_invalid_limits_are_refused_before_creating_files_or_game_objects(self) -> None:
        for options in (["--max-steps", "0"], ["--episodes", "0"], ["--episodes", "2", "--max-steps", "1"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / "rows.jsonl"
                with (
                    mock.patch.object(collect, "Th10Env") as environment,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    collect.main(["--out", str(output), *options])
                environment.assert_not_called()
                self.assertFalse(output.exists())

    def test_a_runtime_refusal_keeps_its_traceback_and_closes_the_env(self) -> None:
        env = mock.MagicMock()
        env.__enter__.return_value = env
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "rows.jsonl"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                mock.patch.object(
                    collect,
                    "run_episodes",
                    side_effect=NotInStage("lost stage"),
                ),
                self.assertRaisesRegex(NotInStage, "lost stage"),
            ):
                collect.main(["--out", str(output)])

        env.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
