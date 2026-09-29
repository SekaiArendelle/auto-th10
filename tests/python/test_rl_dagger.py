import random
import unittest
from unittest import mock

import numpy as np
import torch

from auto_th10 import Action
from auto_th10 import env as env_module
from fakes import FakeSession, make_bullet, make_environment, make_snapshot
from training.policy import EvasivePolicy
from training.rl import (
    ActionSample,
    ActorCritic,
    DaggerBuffer,
    DaggerSample,
    EvasiveTeacher,
    MemoryGymEnv,
    ModelAction,
    ModelSpec,
    collect_dagger_rollout,
    run_dagger_iteration,
)
from training.rl import gym_env as gym_env_module


class FixedLearner:
    def __init__(self, action: ModelAction) -> None:
        self.action = action

    def act(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool = False,
        bomb_allowed: bool = True,
    ) -> ActionSample:
        del observation, deterministic, bomb_allowed
        return ActionSample(action=self.action, log_prob=0.0, value=0.0)


class FailingLearner:
    def act(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool = False,
        bomb_allowed: bool = True,
    ) -> ActionSample:
        del observation, deterministic, bomb_allowed
        raise RuntimeError("learner failed")


class DaggerTests(unittest.TestCase):
    def setUp(self) -> None:
        patchers = (
            mock.patch.object(env_module, "PAUSE_SAMPLE_SECONDS", 0.0),
            mock.patch("auto_th10.restart.TAP_SECONDS", 0.0),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_env(
        self, session: FakeSession, *, action_repeat: int = 1
    ) -> MemoryGymEnv:
        core = make_environment(session)
        with mock.patch.object(gym_env_module, "Th10Env", return_value=core):
            return MemoryGymEnv(action_repeat=action_repeat)

    def dangerous_session(self) -> FakeSession:
        snapshot = make_snapshot(
            player=(0.0, 400.0),
            power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        return FakeSession(snapshots=(snapshot,))

    def test_beta_one_executes_the_teacher_but_records_both_actions(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        teacher = EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=5))
        learner = FixedLearner(ModelAction(3, False))

        rollout = collect_dagger_rollout(
            env,
            learner,
            teacher,
            features,
            steps=1,
            beta=1.0,
            rng=random.Random(1),
        )

        sample = rollout.samples[0]
        self.assertTrue(sample.teacher_action.bomb)
        self.assertFalse(sample.learner_action.bomb)
        self.assertEqual(sample.executed_action, sample.teacher_action)
        self.assertTrue(sample.used_teacher)
        self.assertEqual(sample.episode_frames, 1)
        self.assertTrue(session.inputs[0] & Action.BOMB)

    def test_beta_zero_leaves_control_with_the_learner(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        teacher = EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=5))
        learner = FixedLearner(ModelAction(3, False))

        rollout = collect_dagger_rollout(
            env,
            learner,
            teacher,
            features,
            steps=1,
            beta=0.0,
            rng=random.Random(1),
        )

        sample = rollout.samples[0]
        self.assertEqual(sample.executed_action, sample.learner_action)
        self.assertFalse(sample.used_teacher)
        self.assertFalse(session.inputs[0] & Action.BOMB)
        next_label = teacher.annotate(env.raw_observation)
        self.assertTrue(next_label.bomb)

    def test_buffer_oversamples_rare_bomb_labels(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        teacher = EvasiveTeacher()
        rollout = collect_dagger_rollout(
            env,
            FixedLearner(ModelAction(0, False)),
            teacher,
            features,
            steps=4,
            beta=1.0,
            rng=random.Random(1),
        )
        buffer = DaggerBuffer()
        buffer.extend(rollout.samples)

        self.assertEqual(rollout.samples[0].features.dtype, np.float32)
        self.assertFalse(rollout.samples[0].features.flags.writeable)

        batch = buffer.sample(
            8, bomb_fraction=0.5, rng=random.Random(2)
        )

        self.assertEqual(batch.observations.shape[0], 8)
        self.assertEqual(int(batch.teacher_actions[:, 1].sum().item()), 4)

    def test_buffer_state_round_trips_every_sample_field(self) -> None:
        features = np.asarray((0.25, -0.5, 1.0), dtype=np.float32)
        features.flags.writeable = False
        original = DaggerBuffer(capacity=5)
        original.extend(
            (
                DaggerSample(
                    features=features,
                    teacher_action=ModelAction(1, True),
                    teacher_safe_movements=(False, True) + (False,) * 15,
                    learner_action=ModelAction(2, False),
                    executed_action=ModelAction(1, True),
                    used_teacher=True,
                    reward=1.25,
                    frames=2,
                    episode_frames=30,
                    terminated=False,
                    truncated=True,
                ),
            )
        )

        state = original.state_dict(feature_size=3)
        restored = DaggerBuffer.from_state_dict(
            state, feature_size=3, movement_choices=17
        )
        restored_state = restored.state_dict(feature_size=3)

        self.assertEqual(restored.capacity, 5)
        self.assertEqual(len(restored), 1)
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, restored_state[name]))
            else:
                self.assertEqual(value, restored_state[name])

    def test_buffer_state_rejects_invalid_actions(self) -> None:
        state = DaggerBuffer().state_dict(feature_size=3)
        state["features"] = torch.zeros((1, 3), dtype=torch.float32)
        for name in ("teacher_actions", "learner_actions", "executed_actions"):
            state[name] = torch.tensor(((17, 0),), dtype=torch.int64)
        state["teacher_safe_movements"] = torch.nn.functional.one_hot(
            torch.tensor((0,)), num_classes=17
        ).to(torch.bool)
        for name in ("used_teacher", "terminated", "truncated"):
            state[name] = torch.zeros(1, dtype=torch.bool)
        state["rewards"] = torch.zeros(1, dtype=torch.float64)
        state["frames"] = torch.ones(1, dtype=torch.int64)
        state["episode_frames"] = torch.ones(1, dtype=torch.int64)

        with self.assertRaisesRegex(ValueError, "invalid model action"):
            DaggerBuffer.from_state_dict(
                state, feature_size=3, movement_choices=17
            )

    def test_iteration_pauses_for_updates_and_resumes_afterwards(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        callback_pause_states: list[bool] = []

        result = run_dagger_iteration(
            env,
            model,
            EvasiveTeacher(),
            optimizer,
            DaggerBuffer(),
            features,
            horizon=2,
            beta=1.0,
            batch_size=2,
            update_steps=1,
            rng=random.Random(3),
            after_updates=lambda rollout, updates: callback_pause_states.append(
                session.paused
            ),
        )

        self.assertEqual(len(result.rollout.samples), 2)
        self.assertEqual(len(result.updates), 1)
        self.assertFalse(session.paused)
        self.assertEqual(callback_pause_states, [True])
        self.assertIn(Action.ESCAPE, session.inputs)
        self.assertEqual(result.next_features.shape, features.shape)

    def test_pause_boundary_frames_advance_teacher_cooldown(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        teacher = EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=1))
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        run_dagger_iteration(
            env,
            model,
            teacher,
            optimizer,
            DaggerBuffer(),
            features,
            horizon=1,
            beta=1.0,
            batch_size=1,
            update_steps=0,
            rng=random.Random(5),
        )
        ready = teacher.annotate(env.raw_observation)

        self.assertTrue(ready.bomb)

    def test_a_death_before_pause_opens_becomes_a_terminal_rollout(self) -> None:
        live = make_snapshot(lives=0)
        terminal = make_snapshot(lives=-1, game_over=True)
        session = FakeSession(snapshots=(live, live, terminal), accept_pause=False)
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        callback_pause_states: list[bool] = []

        result = run_dagger_iteration(
            env,
            model,
            EvasiveTeacher(),
            optimizer,
            DaggerBuffer(),
            features,
            horizon=1,
            beta=0.0,
            batch_size=1,
            update_steps=0,
            rng=random.Random(7),
            after_updates=lambda rollout, updates: callback_pause_states.append(
                session.paused
            ),
        )

        self.assertTrue(result.rollout.terminated)
        self.assertFalse(result.rollout.truncated)
        self.assertEqual(result.rollout.boundary_reward, -5.0)
        self.assertGreaterEqual(result.rollout.boundary_frames, 0)
        self.assertFalse(session.paused)
        self.assertEqual(callback_pause_states, [False])
        self.assertTrue(env.raw_observation.snapshot.game_over)

    def test_a_death_while_pause_closes_becomes_a_terminal_rollout(self) -> None:
        terminal = make_snapshot(lives=-1, game_over=True)

        class DeathOnResumeSession(FakeSession):
            def _apply(self, action: object) -> None:
                was_paused = self.paused
                super()._apply(action)
                if action == Action.SHOOT and was_paused and not self.paused:
                    self._snapshots = [terminal]

        session = DeathOnResumeSession(snapshots=(make_snapshot(lives=0),))
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        with torch.no_grad():
            model.movement_head.bias[3] = 100.0
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        callback_pause_states: list[bool] = []

        result = run_dagger_iteration(
            env,
            model,
            EvasiveTeacher(),
            optimizer,
            DaggerBuffer(),
            features,
            horizon=1,
            beta=0.0,
            batch_size=1,
            update_steps=0,
            rng=random.Random(8),
            after_updates=lambda rollout, updates: callback_pause_states.append(
                session.paused
            ),
        )

        self.assertTrue(result.rollout.terminated)
        self.assertFalse(result.rollout.truncated)
        self.assertEqual(result.rollout.boundary_reward, -5.0)
        self.assertGreaterEqual(result.rollout.boundary_frames, 0)
        self.assertFalse(session.paused)
        self.assertEqual(callback_pause_states, [True])
        self.assertTrue(env.raw_observation.snapshot.game_over)

    def test_collection_failure_stops_the_environment(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()

        with self.assertRaisesRegex(RuntimeError, "learner failed"):
            collect_dagger_rollout(
                env,
                FailingLearner(),
                EvasiveTeacher(),
                features,
                steps=1,
                beta=0.0,
                rng=random.Random(4),
            )

        self.assertEqual(session.inputs[-1], Action.NONE)
        with self.assertRaisesRegex(RuntimeError, "after the episode ends"):
            env.step(np.asarray((0, 0), dtype=np.int64))

    def test_iteration_rejects_an_environment_with_step_truncation(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        env.max_steps = 1
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        with self.assertRaisesRegex(ValueError, "max_steps truncation"):
            run_dagger_iteration(
                env,
                model,
                EvasiveTeacher(),
                optimizer,
                DaggerBuffer(),
                features,
                horizon=1,
                beta=1.0,
                batch_size=1,
                update_steps=1,
                rng=random.Random(6),
            )

        self.assertEqual(session.inputs, [])


if __name__ == "__main__":
    unittest.main()
