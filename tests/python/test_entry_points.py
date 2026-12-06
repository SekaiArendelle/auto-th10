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
from training.policy import EvasivePolicy, FixedPolicy, RandomPolicy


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

    def test_invalid_limits_are_refused_before_building_policy_or_environment(self) -> None:
        for options in (
            ["--episodes", "0"],
            ["--max-steps", "0"],
            ["--episodes", "2", "--max-steps", "1"],
        ):
            factory = mock.Mock()
            with (
                self.subTest(options=options),
                mock.patch.object(evaluate, "Th10Env") as environment,
                mock.patch.dict(evaluate.POLICIES, {"evasive": factory}),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                evaluate.main(options)
            self.assertEqual(raised.exception.code, 2)
            environment.assert_not_called()
            factory.assert_not_called()

    def test_evasive_successful_episodes_reset_cooldown_and_dialogue_phase(self) -> None:
        clear = make_snapshot(player=(0.0, 400.0), power=20)
        dangerous = replace(clear, enemy_bullets=(make_bullet(0.0, 400.0),))
        terminal = replace(clear, lives=-1, game_over=True)
        episode = (clear, dangerous, clear, terminal)
        env = make_environment(FakeSession(snapshots=episode + episode))
        policy = EvasivePolicy()
        native_step = env.step
        actions = []

        def step(action: Action) -> object:
            actions.append(action)
            return native_step(action)

        with (
            mock.patch.dict(evaluate.POLICIES, {"evasive": lambda: policy}),
            mock.patch.object(evaluate, "Th10Env", return_value=env),
            mock.patch.object(env, "step", side_effect=step),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(evaluate.main(["--episodes", "2"]), 0)

        self.assertEqual([bool(action & Action.BOMB) for action in actions], [False, True, False] * 2)
        self.assertTrue(all(action & Action.SHOOT for action in actions))

    def test_fixed_and_random_keep_their_phase_and_random_stream_across_episodes(self) -> None:
        snapshot = make_snapshot()
        terminal = replace(snapshot, lives=-1, game_over=True)
        for name, factory in (
            ("fixed", lambda: FixedPolicy(
                (Action.LEFT, Action.RIGHT, Action.UP), frames_per_action=1,
            )),
            ("random", lambda: RandomPolicy(seed=31)),
        ):
            with self.subTest(policy=name):
                baseline = factory()
                expected = [baseline.decide(observe(snapshot)) for _ in range(4)]
                env = make_environment(FakeSession(snapshots=(snapshot, terminal) * 4))
                native_step = env.step
                actions = []

                def step(action: Action) -> object:
                    actions.append(action)
                    return native_step(action)

                with (
                    mock.patch.dict(evaluate.POLICIES, {name: factory}),
                    mock.patch.object(evaluate, "Th10Env", return_value=env),
                    mock.patch.object(env, "step", side_effect=step),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(evaluate.main(["--policy", name, "--episodes", "4"]), 0)
                self.assertEqual(actions, expected)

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

    def test_evasive_package_keeps_raw_snapshots_actual_feedback_and_teacher_metadata(self) -> None:
        from dataclasses import asdict
        import hashlib
        import inspect

        from training.collection import TEACHER_SEMANTICS_VERSION
        from training.demonstrations import load_demonstrations_with_summary
        from training.policy import EvasivePolicy
        from training.rl.actions import encode_action
        from training.rl.features import FeatureSpec
        from training.rl.teacher import EvasiveTeacher
        from training.trajectories import open_dataset, open_trajectory_text

        snapshot = make_snapshot(
            player=(0.0, 400.0), power=20,
            enemies=tuple(make_enemy(float(index), 200.0) for index in range(17)),
        )
        terminal = replace(snapshot, score=123, lives=-1, game_over=True)
        env = make_environment(FakeSession(snapshots=(snapshot, terminal), frame_step=4))
        native_step = env.step
        underlying = EvasivePolicy(horizon=7, bomb_cooldown_frames=5)
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "teacher"
            with (
                mock.patch.dict(collect.POLICIES, {"evasive": lambda: underlying}),
                mock.patch.object(collect, "Th10Env", return_value=env),
                mock.patch.object(env, "step", side_effect=lambda action: native_step(Action.LEFT)),
                mock.patch.object(
                    EvasiveTeacher, "feedback", autospec=True, side_effect=EvasiveTeacher.feedback,
                ) as feedback,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(collect.main(["--dataset", str(output)]), 0)
            info = open_dataset(output, expected_kind="memory")
            self.assertEqual(info.manifest["producer"], {"kind": "script", "name": "evasive"})
            metadata = info.manifest["metadata"]
            self.assertEqual(metadata["episodes"], 1)
            self.assertIsNone(metadata["max_steps"])
            self.assertEqual(metadata["feature_spec"], asdict(FeatureSpec()))
            self.assertEqual(metadata["policy_parameters"], {
                name: getattr(underlying, name) for name in inspect.signature(EvasivePolicy).parameters
            })
            self.assertEqual(metadata["teacher"], {
                "name": "EvasiveTeacher", "semantics_version": TEACHER_SEMANTICS_VERSION,
            })
            root = pathlib.Path(collect.__file__).resolve().parent
            for name in ("collection.py", "rl/teacher.py", "rl/features.py", "rl/actions.py"):
                self.assertEqual(
                    metadata["source_files_sha256"][name],
                    hashlib.sha256((root / name).read_bytes()).hexdigest(),
                )
            with open_trajectory_text(output, expected_kind="memory") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(rows, [to_row(Step(
                episode=0, index=0, observation=observe(snapshot), action=Action.LEFT,
                reward=123.0, next_observation=observe(terminal), terminated=True, frames=4,
            ))])
            self.assertEqual(len(rows[0]["observation"]["enemies"]), 17)
            self.assertEqual(len(rows[0]["next_observation"]["enemies"]), 17)
            feedback.assert_called_once_with(mock.ANY, encode_action(Action.LEFT), frames=4)
            buffer, summary = load_demonstrations_with_summary(
                output, feature_spec=FeatureSpec(),
            )
            self.assertEqual(len(buffer), 1)
            self.assertEqual(summary.completed_episodes, 1)
            self.assertEqual(summary.incomplete_episodes, ())

    def test_evasive_step_failure_does_not_feedback_an_unexecuted_decision(self) -> None:
        from training.rl.teacher import EvasiveTeacher

        env = make_environment(FakeSession(snapshots=(make_snapshot(),)))
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "failed.jsonl"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                mock.patch.object(env, "step", side_effect=NotInStage("failed action")),
                mock.patch.object(EvasiveTeacher, "feedback", autospec=True) as feedback,
                self.assertRaisesRegex(NotInStage, "failed action"),
            ):
                collect.main(["--out", str(output)])
            feedback.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "")
        self.assertTrue(env.session.closed)

    def test_evasive_independent_episodes_reset_cooldown_and_dialogue_phase(self) -> None:
        clear = make_snapshot(player=(0.0, 400.0), power=20)
        dangerous = replace(clear, enemy_bullets=(make_bullet(0.0, 400.0),))
        terminal = replace(clear, lives=-1, game_over=True)
        # Decision snapshots have equal lives, so the old life-increase heuristic cannot
        # substitute for the collector's explicit independent-episode reset.
        episode = (clear, dangerous, clear, terminal)
        env = make_environment(FakeSession(snapshots=episode + episode))
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "episodes.jsonl"
            with (
                mock.patch.object(collect, "Th10Env", return_value=env),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                collect.main(["--episodes", "2", "--out", str(output)])
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["episode"] for row in rows], [0, 0, 0, 1, 1, 1])
        self.assertEqual([bool(row["action"] & Action.BOMB) for row in rows], [False, True, False] * 2)
        self.assertTrue(all(row["action"] & Action.SHOOT for row in rows))

    def test_collection_keeps_teacher_state_until_the_next_successful_reset(self) -> None:
        for capped in (False, True):
            with self.subTest(capped=capped), tempfile.TemporaryDirectory() as directory:
                dangerous = make_snapshot(
                    player=(0.0, 400.0), power=20,
                    enemy_bullets=(make_bullet(0.0, 400.0),),
                )
                terminal = replace(dangerous, lives=-1, game_over=True)
                snapshots = (dangerous,) if capped else (dangerous, terminal)
                env = make_environment(FakeSession(snapshots=snapshots))
                output = pathlib.Path(directory) / "episode.jsonl"
                options = ["--out", str(output)]
                if capped:
                    options += ["--max-steps", "1"]
                with (
                    mock.patch.object(collect, "run_episodes", wraps=collect.run_episodes) as runner,
                    mock.patch.object(collect, "Th10Env", return_value=env),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(collect.main(options), 0)
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0]["action"] & Action.BOMB)
                self.assertEqual(rows[0]["terminated"], not capped)
                policy = runner.call_args.args[1]
                self.assertFalse(policy.decide(observe(dangerous)) & Action.BOMB)

    def test_fixed_and_random_collection_keep_their_original_actions(self) -> None:
        from training.policy import FixedPolicy, RandomPolicy

        snapshot = make_snapshot()
        for name, factory in (
            ("fixed", lambda: FixedPolicy((Action.LEFT, Action.RIGHT), frames_per_action=1)),
            ("random", lambda: RandomPolicy(seed=31)),
        ):
            with self.subTest(policy=name), tempfile.TemporaryDirectory() as directory:
                baseline = factory()
                expected = [int(baseline.decide(observe(snapshot))) for _ in range(4)]
                env = make_environment(FakeSession(snapshots=(snapshot,)))
                output = pathlib.Path(directory) / "baseline.jsonl"
                with (
                    mock.patch.dict(collect.POLICIES, {name: factory}),
                    mock.patch.object(collect, "Th10Env", return_value=env),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    collect.main(["--policy", name, "--max-steps", "4", "--out", str(output)])
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["action"] for row in rows], expected)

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
