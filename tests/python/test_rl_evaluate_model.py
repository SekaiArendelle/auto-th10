import contextlib
import io
import json
import math
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auto_th10 import Action, NotInStage
from fakes import FakeSession, make_bullet, make_environment, make_snapshot
from training import evaluate_model
from training.rl import ActionSample, EvasiveTeacher, MemoryGymEnv, ModelAction, RewardSpec
from training.rl import gym_env as gym_env_module


class FixedLearner:
    def act(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool = False,
        bomb_allowed: bool = True,
    ) -> ActionSample:
        del observation, bomb_allowed
        if not deterministic:
            raise AssertionError("evaluation must request a deterministic action")
        return ActionSample(ModelAction(0, False), log_prob=0.0, value=0.0)


class EvaluateModelTests(unittest.TestCase):
    def make_env(self, session: FakeSession) -> MemoryGymEnv:
        core = make_environment(session)
        with mock.patch.object(gym_env_module, "Th10Env", return_value=core):
            return MemoryGymEnv()

    def reward_spec_from_main(
        self,
        training_state: dict[str, object] | None,
        *options: str,
    ) -> RewardSpec:
        checkpoint = SimpleNamespace(
            feature_spec=object(), model=object(), training_state=training_state
        )
        env = mock.Mock()
        with (
            mock.patch.object(
                evaluate_model, "load_checkpoint", return_value=checkpoint
            ),
            mock.patch.object(
                evaluate_model, "MemoryGymEnv", return_value=env
            ) as make_env,
            mock.patch.object(evaluate_model, "evaluate_episode"),
            mock.patch.object(evaluate_model, "report"),
        ):
            self.assertEqual(evaluate_model.main(list(options)), 0)

        env.close.assert_called_once_with()
        make_env.assert_called_once_with(
            feature_spec=checkpoint.feature_spec,
            reward_spec=make_env.call_args.kwargs["reward_spec"],
            max_steps=None,
        )
        return make_env.call_args.kwargs["reward_spec"]

    def test_defaults_use_the_training_checkpoint(self) -> None:
        args = evaluate_model.build_parser().parse_args([])

        self.assertEqual(args.checkpoint, evaluate_model.DEFAULT_CHECKPOINT)
        self.assertEqual(args.episodes, 1)
        self.assertIsNone(args.max_steps)
        self.assertIsNone(args.reward_mode)
        self.assertIsNone(args.score_scale)

    def test_reward_configuration_is_restored_from_the_checkpoint(self) -> None:
        for mode in ("score", "shaped"):
            with self.subTest(mode=mode):
                spec = self.reward_spec_from_main(
                    {"config": {"reward_mode": mode, "score_scale": 2_000_000.0}}
                )

                self.assertEqual(spec, RewardSpec(mode=mode, score_scale=2_000_000.0))

    def test_old_checkpoints_fall_back_to_the_existing_shaped_reward(self) -> None:
        for state in (None, {}, {"config": {}}, {"config": {"gamma": 0.99}}):
            with self.subTest(state=state):
                self.assertEqual(self.reward_spec_from_main(state), RewardSpec())

    def test_missing_reward_fields_fall_back_individually(self) -> None:
        for config, expected in (
            ({"reward_mode": "score"}, RewardSpec(mode="score")),
            ({"score_scale": 20_000.0}, RewardSpec(score_scale=20_000.0)),
        ):
            with self.subTest(config=config):
                spec = self.reward_spec_from_main({"config": config})

                self.assertEqual(spec, expected)

    def test_cli_overrides_each_reward_field_independently(self) -> None:
        state = {"config": {"reward_mode": "score", "score_scale": 2_000_000.0}}
        for options, expected in (
            (
                ("--reward-mode", "shaped"),
                RewardSpec(mode="shaped", score_scale=2_000_000.0),
            ),
            (
                ("--score-scale", "10000"),
                RewardSpec(mode="score", score_scale=10_000.0),
            ),
            (
                ("--reward-mode", "shaped", "--score-scale", "10000"),
                RewardSpec(mode="shaped", score_scale=10_000.0),
            ),
        ):
            with self.subTest(options=options):
                self.assertEqual(self.reward_spec_from_main(state, *options), expected)

    def test_cli_can_override_a_checkpoint_without_training_state(self) -> None:
        spec = self.reward_spec_from_main(
            None, "--reward-mode", "score", "--score-scale", "500000"
        )

        self.assertEqual(spec, RewardSpec(mode="score", score_scale=500_000.0))

    def test_cli_rejects_invalid_reward_mode_and_scale_before_loading(self) -> None:
        for option in (
            "--reward-mode=other",
            "--reward-mode=SCORE",
            "--score-scale=0",
            "--score-scale=-1",
            "--score-scale=nan",
            "--score-scale=inf",
            "--score-scale=-inf",
            "--score-scale=true",
        ):
            with (
                self.subTest(option=option),
                mock.patch.object(evaluate_model, "load_checkpoint") as load,
                mock.patch.object(evaluate_model, "MemoryGymEnv") as make_env,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as refused,
            ):
                evaluate_model.main([option])

            self.assertEqual(refused.exception.code, 2)
            load.assert_not_called()
            make_env.assert_not_called()

    def test_invalid_saved_rewards_are_refused_before_constructing_the_env(
        self,
    ) -> None:
        for config in (
            [],
            None,
            {"reward_mode": "other"},
            {"reward_mode": True},
            {"reward_mode": None},
            {"score_scale": 0.0},
            {"score_scale": -1.0},
            {"score_scale": math.nan},
            {"score_scale": math.inf},
            {"score_scale": True},
            {"score_scale": "1000000"},
            {"score_scale": None},
        ):
            checkpoint = SimpleNamespace(training_state={"config": config})
            stderr = io.StringIO()
            with (
                self.subTest(config=config),
                mock.patch.object(
                    evaluate_model, "load_checkpoint", return_value=checkpoint
                ),
                mock.patch.object(evaluate_model, "MemoryGymEnv") as make_env,
                contextlib.redirect_stderr(stderr),
            ):
                self.assertEqual(evaluate_model.main([]), 1)

            self.assertIn("config", stderr.getvalue())
            make_env.assert_not_called()

    def test_explicit_overrides_replace_invalid_saved_reward_fields(self) -> None:
        spec = self.reward_spec_from_main(
            {"config": {"reward_mode": "other", "score_scale": 0.0}},
            "--reward-mode", "score", "--score-scale", "1000000",
        )

        self.assertEqual(spec, RewardSpec(mode="score"))

    def test_multiple_episodes_cannot_split_one_live_run_at_a_step_limit(
        self,
    ) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                evaluate_model.main(["--episodes", "2", "--max-steps", "10"])

        self.assertEqual(raised.exception.code, 2)

    def test_a_runtime_refusal_keeps_its_traceback_and_closes_the_env(self) -> None:
        env = mock.Mock()
        checkpoint = SimpleNamespace(
            feature_spec=object(), model=object(), training_state=None
        )

        with (
            mock.patch.object(
                evaluate_model,
                "load_checkpoint",
                return_value=checkpoint,
            ),
            mock.patch.object(evaluate_model, "MemoryGymEnv", return_value=env),
            mock.patch.object(
                evaluate_model,
                "evaluate_episode",
                side_effect=NotInStage("lost stage"),
            ),
            self.assertRaisesRegex(NotInStage, "lost stage"),
        ):
            evaluate_model.main([])

        env.close.assert_called_once_with()

    def test_episode_executes_only_the_model_and_measures_teacher_disagreement(
        self,
    ) -> None:
        player = (0.0, 400.0)
        session = FakeSession(
            snapshots=(
                make_snapshot(
                    player=player,
                    power=20,
                    enemy_bullets=(make_bullet(*player),),
                ),
                make_snapshot(player=player, score=123, game_over=True),
            )
        )
        env = self.make_env(session)

        result = evaluate_model.evaluate_episode(
            env,
            FixedLearner(),
            EvasiveTeacher(),
            episode=2,
        )

        self.assertEqual(result.episode, 2)
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.score, 123)
        self.assertEqual(result.ending, "game_over")
        self.assertEqual(result.bombs, 0)
        self.assertEqual(result.bomb_false_negatives, 1)
        self.assertEqual(result.bomb_recall, 0.0)
        self.assertFalse(session.inputs[0] & Action.BOMB)

    def test_json_report_contains_episode_and_aggregate_metrics(self) -> None:
        result = evaluate_model.ModelEpisodeResult(
            episode=0,
            steps=4,
            frames=4,
            score=100,
            total_reward=1.0,
            ending="step_limit",
            bombs=2,
            movement_matches=3,
            bomb_true_positives=1,
            bomb_false_positives=1,
            bomb_false_negatives=1,
            bomb_true_negatives=1,
        )
        stream = io.StringIO()

        with contextlib.redirect_stdout(stream):
            evaluate_model.report([result], as_json=True)

        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(rows[0]["bomb_precision"], 0.5)
        self.assertEqual(rows[0]["bomb_recall"], 0.5)
        self.assertEqual(rows[1]["episodes"], 1)
        self.assertEqual(rows[1]["movement_agreement"], 0.75)


if __name__ == "__main__":
    unittest.main()
