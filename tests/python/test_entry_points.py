import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from auto_th import Transition
from auto_th10 import Action, NotInStage, Resource
from auto_th11.session import Frame as Th11Frame
from fakes import make_bullet, make_enemy, make_laser, make_snapshot, observe
from training import collect, evaluate, games, trace
from training.dataset import SCHEMA_VERSION, to_row
from training.loop import EpisodeResult, Step
from training.policy import EvasivePolicy


class EvaluateTests(unittest.TestCase):
    def test_the_documented_defaults_are_the_real_ones(self) -> None:
        args = evaluate.build_parser().parse_args(["--game", "th11"])

        self.assertEqual(args.game, "th11")
        self.assertEqual(args.policy, "evasive")
        self.assertEqual(args.episodes, 1)
        self.assertIsNone(args.max_steps)
        self.assertIsNone(args.trace)

    def test_trace_separates_requested_action_from_result(self) -> None:
        from_frame = observe(make_snapshot(
            player=(0, 300), power=100, enemy_bullets=(make_bullet(0, 300, size=40, dy=0),),
        ))
        to_frame = observe(make_snapshot(lives=-1, game_over=True))
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(games, "make_environment") as factory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = pathlib.Path(directory, "new", "run.jsonl")
            env = factory.return_value.__enter__.return_value
            env.reset.return_value = from_frame
            env.frames = 0
            env.step.return_value = Transition(from_frame, Action.NONE, to_frame, 3, True)
            args = ["--game", "th10", "--trace", str(path)]
            evaluate.main(args)
            header, step, end = map(json.loads, path.read_text().splitlines())
            self.assertEqual(header["game"], "th10")
            self.assertEqual(step["decision"]["bomb_reason"], "predictive")
            self.assertEqual(step["decision"]["first_hit"], 1)
            self.assertEqual(step["frames"], 3)
            self.assertEqual(step["applied"], "NONE")
            self.assertIn("BOMB", step["requested"])
            self.assertIn("life_lost", step["events"])
            self.assertIn("action_changed", step["events"])
            self.assertNotIn("bomb_applied", step["events"])
            self.assertEqual(end["ending"], "game_over")
            with self.assertRaises(FileExistsError):
                evaluate.main(args)
            factory.assert_called_once()

    def test_invalid_limits_do_not_reserve_trace_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            path = pathlib.Path(directory, "trace.jsonl")
            for option, limit in (("--episodes", "2"), ("--episodes", "0"), ("--max-steps", "0")):
                with self.assertRaises(SystemExit):
                    evaluate.main(["--game", "th11", "--trace", str(path), option, limit])
                self.assertFalse(path.exists())

    def test_trace_th11_rescue(self) -> None:
        view = make_snapshot(
            power=40, player=(0, 300), enemy_bullets=(make_bullet(0, 300),),
        ).to_observation()
        hit = replace(view, inventory=replace(view.inventory, deathbomb_frames=2))
        start, middle, end = Th11Frame(20, view, 2), Th11Frame(21, hit, 2), Th11Frame(22, view, 2)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(games, "make_environment") as factory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = pathlib.Path(directory, "run.jsonl")
            env = factory.return_value.__enter__.return_value
            env.reset.return_value = start
            env.frames = 0
            env.step.side_effect = [
                Transition(start, Action.NONE, middle, 1, False),
                Transition(middle, Action.BOMB, end, 1, False),
            ]
            evaluate.main(["--game", "th11", "--max-steps", "2", "--trace", str(path)])
            header, first, rescue, result = map(json.loads, path.read_text().splitlines())
            self.assertEqual(header["game"], "th11")
            self.assertEqual(first["decision"]["first_hit"], 1)
            self.assertNotIn("bomb_requested", first["events"])
            self.assertIn("deathbomb_window", first["events"])
            self.assertEqual(rescue["frame"], 1)
            self.assertEqual(rescue["decision"]["bomb_reason"], "deathbomb")
            self.assertIsNone(rescue["decision"]["first_hit"])
            self.assertEqual(result["ending"], "step_limit")

    def test_trace_restarts_frame_and_drift_tracking_each_episode(self) -> None:
        stream = io.StringIO()
        recorder = trace.PlayTrace(stream, "th10", EvasivePolicy())
        frame = observe(make_snapshot())
        for episode in range(2):
            recorder.record(Step(episode, 0, 3, Action.NONE, frame, Action.NONE, 0.0, frame, True))
            recorder.drifting = True
            recorder.finish(EpisodeResult(episode, 1, 3, 0, 0.0, "game_over"))
            self.assertFalse(recorder.drifting)
        rows = map(json.loads, stream.getvalue().splitlines())
        self.assertEqual([row["frame"] for row in rows if row["type"] == "step"], [0, 0])

    def test_event_windows_merge_and_stop_at_episode_end(self) -> None:
        stream = io.StringIO()
        for i in range(9):
            row = {"type": "end" if i == 5 else "step", "step": i,
                   "events": ["life_lost"] if i in (2, 4, 8) else ["frame_gap"]}
            print(json.dumps(row), file=stream)
        stream.seek(0)
        rows = trace.event_rows(stream, "life_lost", 1)
        self.assertEqual([json.loads(line)["step"] for line in rows], [1, 2, 3, 4, 7, 8])

    def test_snapshot_arguments_are_validated_before_opening_game_or_trace(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(games, "make_environment") as factory,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            path = pathlib.Path(directory, "run.jsonl")
            for options in (
                ["--trace-snapshots", "12"],
                ["--trace", str(path), "--trace-snapshots", "-1"],
                ["--trace", str(path), "--trace-snapshots", "121"],
            ):
                with self.assertRaises(SystemExit):
                    evaluate.main(["--game", "th10", *options])
                self.assertFalse(path.exists())
            factory.assert_not_called()

    def test_snapshot_windows_keep_geometry_merge_and_do_not_cross_episodes(self) -> None:
        stream = io.StringIO()
        policy = EvasivePolicy(confirm_power_bombs=True)
        recorder = trace.PlayTrace(stream, "th10", policy, snapshot_context=2)
        frame = observe(make_snapshot(enemy_bullets=(make_bullet(1, 2, dx=3, dy=4),)))
        dead = observe(make_snapshot(lives=1))
        for index in range(9):
            target = dead if index in (3, 5) else frame
            recorder.record(Step(0, index, 1, Action.NONE, frame, Action.NONE, 0, target, False))
            self.assertLessEqual(len(recorder._snapshots), 2)
        recorder.finish(EpisodeResult(0, 9, 9, 0, 0.0, "step_limit"))
        recorder.record(Step(1, 0, 1, Action.NONE, frame, Action.NONE, 0, dead, False))
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        snapshots = [r for r in rows if r["type"] == "snapshot"]
        self.assertEqual([(r["episode"], r["step"]) for r in snapshots],
                         [(0, i) for i in range(1, 8)] + [(1, 0)])
        bullet = snapshots[0]["before"]["enemy_bullets"][0]
        self.assertEqual((bullet["x"], bullet["y"], bullet["dx"], bullet["dy"]), (1, 2, 3, 4))
        stream.seek(0)
        events = [json.loads(line) for line in trace.event_rows(stream, "life_lost", 1)]
        self.assertEqual([(r["episode"], r["step"]) for r in events],
                         [(0, i) for i in range(2, 7)] + [(1, 0)])

    def test_trace_records_delivery_evidence_and_timing(self) -> None:
        start = observe(make_snapshot(power=80, player=(0, 400), enemy_bullets=(make_bullet(0, 400),)))
        spent = observe(make_snapshot(power=60))
        policy = EvasivePolicy(confirm_power_bombs=True)
        requested = policy.recommend(start.to_observation())
        policy.commit(requested)
        policy.observe_result(spent.to_observation())
        stream = io.StringIO()
        recorder = trace.PlayTrace(stream, "th10", policy)
        recorder.record(Step(0, 0, 1, requested, start, requested, 0, spent, False, 0.001, 0.002))
        header, step = map(json.loads, stream.getvalue().splitlines())
        self.assertEqual(header["version"], 2)
        self.assertIn("bomb_confirmed", step["events"])
        self.assertEqual(step["bomb"]["state"], "confirmed")
        self.assertEqual(step["timing"], {"decision_seconds": 0.001, "transition_seconds": 0.002})

    def test_game_is_required_before_play_or_recording(self) -> None:
        for command in (evaluate, collect):
            with (
                self.subTest(command=command.__name__),
                mock.patch.object(games, "make_environment") as open_env,
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                command.main([])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--game", stderr.getvalue())
            open_env.assert_not_called()

    def test_explicit_th10_runs_with_the_selected_environment(self) -> None:
        with (
            mock.patch.object(games, "Th10Env") as constructor,
            mock.patch.object(evaluate, "run_episodes") as run,
        ):
            self.assertEqual(evaluate.main(["--game", "th10"]), 0)

        constructor.assert_called_once()
        run.assert_called_once()
        env, policy, episodes = run.call_args.args
        self.assertIs(env, constructor.return_value.__enter__.return_value)
        self.assertIsNotNone(policy.bomb_status)
        self.assertEqual(episodes, 1)

    def test_th11_is_evaluation_only(self) -> None:
        with mock.patch.object(games, "Th11Env") as constructor, mock.patch.object(evaluate, "run_episodes") as run:
            with self.assertRaises(ValueError):
                games.make_environment("th11", 2)
            evaluate.main(["--game", "th11"])
        constructor.assert_called_once_with()
        self.assertIs(run.call_args.args[0], constructor.return_value.__enter__.return_value)

    def test_th15_uses_default_evasive_policy_for_one_attempt(self) -> None:
        with mock.patch.object(games, "Th15Env") as constructor, mock.patch.object(evaluate, "run_episodes") as run:
            with self.assertRaises(ValueError):
                games.make_environment("th15", 2)
            evaluate.main(["--game", "th15"])
        constructor.assert_called_once_with()
        env, policy, episodes = run.call_args.args
        self.assertIs(env, constructor.return_value.__enter__.return_value)
        self.assertIsInstance(policy, EvasivePolicy)
        self.assertEqual(policy.bomb_frames, EvasivePolicy().bomb_frames)
        self.assertEqual(episodes, 1)
        self.assertIsNone(policy.bomb_status)

    def test_collect_rejects_th11_before_opening_an_environment(self) -> None:
        with (
            mock.patch.object(games, "Th10Env") as constructor,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            collect.main(["--game", "th11"])

        self.assertEqual(error.exception.code, 2)
        self.assertIn("--game", stderr.getvalue())
        self.assertIn("th11", stderr.getvalue())
        constructor.assert_not_called()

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
            mock.patch.object(games, "Th10Env", return_value=env),
            mock.patch.object(
                evaluate,
                "run_episodes",
                side_effect=NotInStage("lost stage"),
            ),
            self.assertRaisesRegex(NotInStage, "lost stage"),
        ):
            evaluate.main(["--game", "th10"])

        env.__exit__.assert_called_once()


class CollectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.step = Step(
            episode=0,
            index=3,
            frames=1,
            requested=Action.SHOOT,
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

        self.assertEqual(row["schema_version"], SCHEMA_VERSION)
        self.assertEqual(row["observation"]["score"], 42)
        self.assertEqual(row["observation"]["player"], {"x": 10.0, "y": 20.0})
        self.assertEqual(row["next_observation"]["score"], 44)
        self.assertEqual(row["action"], int(Action.SHOOT))
        self.assertEqual(row["reward"], 2.0)

    def test_the_row_carries_every_snapshot_object_field(self) -> None:
        step = Step(
            episode=0,
            index=0,
            frames=1,
            requested=Action.NONE,
            observation=observe(
                make_snapshot(
                    enemies=(make_enemy(3.0, 4.0, size=24.0),),
                    enemy_bullets=(make_bullet(5.0, 6.0, size=8.0, dx=1.0, dy=2.0),),
                    enemy_lasers=(make_laser(7.0, 8.0, size=10.0, radian=0.5),),
                    resources=(Resource(9.0, 10.0, 999),),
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
        self.assertEqual(snapshot["resources"], [{"x": 9.0, "y": 10.0, "kind": 999}])

    def test_rows_land_under_runs_by_default(self) -> None:
        args = collect.build_parser().parse_args(["--game", "th10"])

        self.assertIsNone(args.out)
        self.assertEqual(collect.DEFAULT_DIRECTORY.name, "runs")

    def test_a_runtime_refusal_keeps_its_traceback_and_closes_the_env(self) -> None:
        env = mock.MagicMock()
        env.__enter__.return_value = env
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "rows.jsonl"
            with (
                mock.patch.object(games, "Th10Env", return_value=env),
                mock.patch.object(
                    collect,
                    "run_episodes",
                    side_effect=NotInStage("lost stage"),
                ),
                self.assertRaisesRegex(NotInStage, "lost stage"),
            ):
                collect.main(["--game", "th10", "--out", str(output)])

        env.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
