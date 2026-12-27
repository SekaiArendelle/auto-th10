import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from auto_th10 import Action, NotInStage, Resource
from fakes import make_bullet, make_enemy, make_laser, make_snapshot, observe
from training import collect, evaluate, games
from training.dataset import SCHEMA_VERSION, to_row
from training.loop import EpisodeResult, Step


class EvaluateTests(unittest.TestCase):
    def test_the_documented_defaults_are_the_real_ones(self) -> None:
        args = evaluate.build_parser().parse_args(["--game", "th11"])

        self.assertEqual(args.game, "th11")
        self.assertEqual(args.policy, "evasive")
        self.assertEqual(args.episodes, 1)
        self.assertIsNone(args.max_steps)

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
        self.assertIs(run.call_args.args[0], constructor.return_value.__enter__.return_value)

    def test_th11_is_evaluation_only(self) -> None:
        with mock.patch.object(games, "Th11Env") as constructor, mock.patch.object(evaluate, "run_episodes") as run:
            with self.assertRaises(ValueError):
                games.make_environment("th11", 2)
            evaluate.main(["--game", "th11"])
        constructor.assert_called_once_with()
        self.assertIs(run.call_args.args[0], constructor.return_value.__enter__.return_value)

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
