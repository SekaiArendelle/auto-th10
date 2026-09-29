import unittest
from unittest import mock

import numpy as np

from auto_th10 import TRAIN_PRESET, Action
from auto_th10 import env as env_module
from fakes import FakeSession, make_bullet, make_environment, make_snapshot
from training.policy import EvasivePolicy
from training.rl import EvasiveTeacher, MemoryGymEnv, ModelAction
from training.rl import gym_env as gym_env_module


class FakeCore:
    """A core environment that only counts its closes.

    The real Th10Env cannot be built without a game, so the one the adapter builds
    is patched to this, which is how what close() does to it is observed.
    """

    def __init__(self) -> None:
        self.closes = 0

    def close(self) -> None:
        self.closes += 1


class MemoryGymEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(env_module, "PAUSE_SAMPLE_SECONDS", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_env(
        self,
        session: FakeSession,
        *,
        action_repeat: int = 1,
        max_steps: int | None = None,
    ) -> MemoryGymEnv:
        """An adapter over a fake session: the core environment it builds is patched."""

        core = make_environment(session)
        with mock.patch.object(gym_env_module, "Th10Env", return_value=core):
            return MemoryGymEnv(action_repeat=action_repeat, max_steps=max_steps)

    def test_reset_returns_a_bounded_float32_observation(self) -> None:
        env = self.make_env(FakeSession(snapshots=(make_snapshot(score=100),)))

        observation, info = env.reset(seed=7)

        self.assertEqual(observation.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(env.action_space.nvec.tolist(), [17, 2])
        self.assertEqual(info["score"], 100)
        self.assertEqual(info["steps"], 0)

    def test_raw_observation_matches_the_encoded_gym_observation(self) -> None:
        env = self.make_env(
            FakeSession(snapshots=(make_snapshot(score=100, player=(3.0, 4.0)),))
        )

        encoded, _ = env.reset()

        self.assertTrue(
            np.array_equal(
                encoded,
                np.asarray(
                    env.encoder.encode(
                        env.raw_observation,
                        frames_since_bomb=env.frames_since_bomb,
                    ),
                    dtype=np.float32,
                ),
            )
        )

    def test_raw_observation_requires_reset(self) -> None:
        env = self.make_env(FakeSession())

        with self.assertRaisesRegex(RuntimeError, "before reading raw_observation"):
            _ = env.raw_observation

    def test_dagger_annotation_tracks_the_gym_frames_actually_applied(self) -> None:
        dangerous = make_snapshot(
            player=(0.0, 400.0),
            power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        env = self.make_env(FakeSession(snapshots=(dangerous,)), action_repeat=4)
        teacher = EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=5))
        env.reset()
        label = teacher.annotate(env.raw_observation)
        learner_action = ModelAction(label.movement, True)

        _, _, _, _, info = env.step(
            np.asarray(
                [learner_action.movement, learner_action.bomb], dtype=np.int64
            )
        )
        teacher.feedback(learner_action, frames=int(info["delta_frames"]))
        next_label = teacher.annotate(env.raw_observation)

        self.assertTrue(label.bomb)
        self.assertEqual(info["delta_frames"], 4)
        self.assertFalse(next_label.bomb)

    def test_step_decodes_heads_and_pulses_shoot_on_a_quiet_field(self) -> None:
        session = FakeSession(snapshots=(make_snapshot(), make_snapshot(), make_snapshot()))
        env = self.make_env(session)
        env.reset()

        _, _, _, _, first_info = env.step(np.asarray([3, 1], dtype=np.int64))
        _, _, _, _, second_info = env.step(np.asarray([3, 0], dtype=np.int64))

        self.assertEqual(
            first_info["native_action"], int(Action.RIGHT | Action.SHOOT | Action.BOMB)
        )
        self.assertEqual(second_info["native_action"], int(Action.RIGHT))
        self.assertEqual(session.inputs[0], Action.RIGHT | Action.SHOOT | Action.BOMB)
        self.assertEqual(session.inputs[1], Action.RIGHT | Action.SHOOT)
        self.assertEqual(session.inputs[2], Action.RIGHT)

    def test_consecutive_bomb_decisions_have_separate_key_presses(self) -> None:
        session = FakeSession(snapshots=(make_snapshot(), make_snapshot(), make_snapshot()))
        env = self.make_env(session)
        env.reset()

        first = env.step(np.asarray([0, 1], dtype=np.int64))
        second = env.step(np.asarray([0, 1], dtype=np.int64))

        self.assertAlmostEqual(first[1], -1.999)
        self.assertAlmostEqual(second[1], -1.999)
        self.assertTrue(session.inputs[0] & Action.BOMB)
        self.assertFalse(session.inputs[1] & Action.BOMB)
        self.assertTrue(session.inputs[2] & Action.BOMB)
        self.assertFalse(session.inputs[3] & Action.BOMB)

    def test_bomb_history_uses_actual_elapsed_frames(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(power=20),
                make_snapshot(power=0),
                make_snapshot(power=0),
            ),
            frame_step=2,
        )
        env = self.make_env(session, action_repeat=2)
        initial, _ = env.reset()

        after_bomb, _, _, _, bomb_info = env.step(
            np.asarray([0, 1], dtype=np.int64)
        )
        later, _, _, _, later_info = env.step(
            np.asarray([0, 0], dtype=np.int64)
        )

        self.assertEqual(initial[7], 1.0)
        self.assertEqual(bomb_info["delta_frames"], 4)
        self.assertEqual(bomb_info["frames_since_bomb"], 3)
        self.assertEqual(later_info["frames_since_bomb"], 7)
        self.assertLess(after_bomb[7], later[7])

    def test_previous_movement_history_tracks_elapsed_frames(self) -> None:
        session = FakeSession(snapshots=(make_snapshot(),), frame_step=2)
        env = self.make_env(session)
        env.reset()

        observation, _, _, _, info = env.step(
            np.asarray([3, 0], dtype=np.int64)
        )

        self.assertEqual(info["previous_movement"], 3)
        self.assertEqual(info["frames_since_movement_change"], 2)
        self.assertEqual(observation[15], 1.0)
        self.assertAlmostEqual(observation[29], 2.0 / 120.0)

    def test_bomb_during_cooldown_is_penalized_with_remaining_power(self) -> None:
        session = FakeSession(snapshots=(make_snapshot(power=40),), frame_step=1)
        env = self.make_env(session)
        env.reset()

        env.step(np.asarray([0, 1], dtype=np.int64))
        _, reward, _, _, info = env.step(np.asarray([0, 1], dtype=np.int64))

        self.assertFalse(info["bomb_allowed"])
        self.assertEqual(info["reward/invalid_bomb"], -2.0)
        self.assertAlmostEqual(reward, -1.999)

    def test_unavailable_bomb_does_not_start_bomb_history(self) -> None:
        session = FakeSession(
            snapshots=(make_snapshot(power=19), make_snapshot(power=20))
        )
        env = self.make_env(session)
        env.reset()

        observation, _, _, _, info = env.step(
            np.asarray([0, 1], dtype=np.int64)
        )

        self.assertIsNone(info["frames_since_bomb"])
        self.assertEqual(observation[7], 1.0)

    def test_unavailable_bomb_ages_existing_bomb_history(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(power=20),
                make_snapshot(power=19),
                make_snapshot(power=19),
            ),
            frame_step=2,
        )
        env = self.make_env(session)
        env.reset()

        _, _, _, _, available = env.step(np.asarray([0, 1], dtype=np.int64))
        observation, _, _, _, unavailable = env.step(
            np.asarray([0, 1], dtype=np.int64)
        )

        self.assertEqual(available["frames_since_bomb"], 1)
        self.assertEqual(unavailable["frames_since_bomb"], 3)
        self.assertGreater(observation[7], -1.0)

    def test_action_repeat_accumulates_frames_but_penalizes_a_bomb_once(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(score=0),
                make_snapshot(score=100),
                make_snapshot(score=300),
            ),
            frame_step=2,
        )
        env = self.make_env(session, action_repeat=2)
        env.reset()

        _, reward, terminated, truncated, info = env.step(
            np.asarray([0, 1], dtype=np.int64)
        )

        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["delta_frames"], 4)
        self.assertAlmostEqual(info["reward/score"], 0.0003)
        self.assertAlmostEqual(info["reward/survival"], 0.004)
        self.assertAlmostEqual(info["reward/invalid_bomb"], -2.0)
        self.assertAlmostEqual(reward, -1.9957)
        self.assertTrue(session.inputs[-2] & Action.BOMB)
        self.assertFalse(session.inputs[-1] & Action.BOMB)

    def test_game_over_terminates_and_releases_input(self) -> None:
        session = FakeSession(
            snapshots=(make_snapshot(lives=0), make_snapshot(lives=-1, game_over=True))
        )
        env = self.make_env(session, action_repeat=3)
        env.reset()

        _, reward, terminated, truncated, info = env.step(
            np.asarray([0, 0], dtype=np.int64)
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, -5.0)
        self.assertEqual(info["reward/game_over"], -3.0)
        self.assertEqual(session.inputs[-1], Action.NONE)

    def test_step_limit_truncates_and_releases_input(self) -> None:
        session = FakeSession()
        env = self.make_env(session, max_steps=1)
        env.reset()

        _, _, terminated, truncated, _ = env.step(
            np.asarray([0, 0], dtype=np.int64)
        )

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(session.inputs[-1], Action.NONE)

        with self.assertRaisesRegex(RuntimeError, "after the episode ends"):
            env.step(np.asarray([0, 0], dtype=np.int64))
        self.assertEqual(session.inputs[-1], Action.NONE)

    def test_invalid_action_is_rejected_before_input(self) -> None:
        session = FakeSession()
        env = self.make_env(session)
        env.reset()

        with self.assertRaises(ValueError):
            env.step(np.asarray([17, 0], dtype=np.int64))

        self.assertEqual(session.inputs, [])

    def test_pause_and_resume_return_their_verified_feature_vectors(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(score=10, player=(1.0, 2.0)),
                make_snapshot(score=20, player=(3.0, 4.0)),
            )
        )
        env = self.make_env(session)
        initial, _ = env.reset()

        paused, pause_info = env.pause()
        resumed, resume_info = env.resume()

        self.assertTrue(env.observation_space.contains(paused))
        self.assertTrue(env.observation_space.contains(resumed))
        self.assertFalse(np.array_equal(initial, paused))
        self.assertTrue(np.array_equal(paused, resumed))
        self.assertGreaterEqual(pause_info["delta_frames"], 0)
        self.assertGreater(resume_info["delta_frames"], 0)
        env.step(np.asarray([0, 0], dtype=np.int64))

    def test_live_pause_and_resume_report_boundary_rewards(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(score=10, lives=2),
                make_snapshot(score=1010, lives=1),
                make_snapshot(score=2010, lives=1),
            )
        )
        env = self.make_env(session)
        env.reset()

        _, pause_info = env.pause()
        _, resume_info = env.resume()

        self.assertFalse(pause_info["terminated"])
        self.assertEqual(pause_info["reward/score"], 0.001)
        self.assertEqual(pause_info["reward/life"], -2.0)
        self.assertFalse(resume_info["terminated"])
        self.assertEqual(resume_info["reward/score"], 0.001)

    def test_pause_reports_a_run_that_ended_while_the_menu_opened(self) -> None:
        session = FakeSession(
            snapshots=(
                make_snapshot(lives=0),
                make_snapshot(lives=-1, game_over=True),
            )
        )
        env = self.make_env(session)
        env.reset()

        terminal, info = env.pause()

        self.assertTrue(env.observation_space.contains(terminal))
        self.assertTrue(info["terminated"])
        self.assertEqual(info["reward/life"], -2.0)
        self.assertEqual(info["reward/game_over"], -3.0)
        self.assertEqual(info["reward/total"], -5.0)
        self.assertFalse(session.paused)
        with self.assertRaisesRegex(RuntimeError, "after the episode ends"):
            env.step(np.asarray([0, 0], dtype=np.int64))

    def test_resume_reports_a_run_that_ended_as_the_menu_closed(self) -> None:
        terminal = make_snapshot(lives=-1, game_over=True)

        class DeathOnResumeSession(FakeSession):
            def _apply(self, action: object) -> None:
                was_paused = self.paused
                super()._apply(action)
                if action == Action.SHOOT and was_paused and not self.paused:
                    self._snapshots = [terminal]

        session = DeathOnResumeSession(snapshots=(make_snapshot(lives=0),))
        env = self.make_env(session)
        env.reset()
        env.pause()

        observation, info = env.resume()

        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(info["terminated"])
        self.assertEqual(info["reward/life"], -2.0)
        self.assertEqual(info["reward/game_over"], -3.0)
        self.assertEqual(info["reward/total"], -5.0)
        self.assertFalse(session.paused)
        with self.assertRaisesRegex(RuntimeError, "after the episode ends"):
            env.step(np.asarray([0, 0], dtype=np.int64))

    def test_pause_requires_a_live_episode(self) -> None:
        env = self.make_env(FakeSession())

        with self.assertRaisesRegex(RuntimeError, "before pause"):
            env.pause()

    def test_reset_during_pause_preserves_the_resumable_boundary(self) -> None:
        session = FakeSession()
        env = self.make_env(session)
        env.reset()
        env.pause()

        with self.assertRaisesRegex(RuntimeError, "call resume"):
            env.reset()

        observation, _ = env.resume()
        self.assertTrue(env.observation_space.contains(observation))
        self.assertFalse(session.paused)

    def test_close_from_a_pause_does_not_resume_the_game(self) -> None:
        session = FakeSession()
        env = self.make_env(session)
        env.reset()
        env.pause()

        env.close()

        self.assertTrue(session.paused)
        self.assertEqual(session.inputs[-1], Action.NONE)
        self.assertTrue(session.closed)

    def test_close_releases_input_and_closes_the_session(self) -> None:
        session = FakeSession()
        env = self.make_env(session)
        env.reset()
        env.step(np.asarray([3, 0], dtype=np.int64))

        env.close()

        self.assertEqual(session.inputs[-1], Action.NONE)
        self.assertTrue(session.closed)

    def test_close_closes_the_environment_it_built(self) -> None:
        core = FakeCore()
        with mock.patch.object(gym_env_module, "Th10Env", return_value=core) as built:
            env = MemoryGymEnv()

        env.close()

        self.assertEqual(built.call_args.kwargs["settings"], TRAIN_PRESET)
        self.assertEqual(core.closes, 1)


if __name__ == "__main__":
    unittest.main()
