from dataclasses import replace
import random
import unittest
from unittest import mock

import numpy as np
import torch

from auto_th10 import Action, GameplayNotActive, Snapshot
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
from training.rl import dagger as dagger_module
from training.rl import gym_env as gym_env_module
from training.rl.curriculum import CurriculumSpec, TeacherCurriculum
from training.rl.imitation import ImitationMetrics


def buffer_sample(index: int) -> DaggerSample:
    movement = index % 17
    return DaggerSample(
        features=np.asarray((index, -index), dtype=np.float32),
        teacher_action=ModelAction(movement, index % 3 == 0),
        teacher_safe_movements=tuple(value == movement for value in range(17)),
        learner_action=ModelAction(0, False),
        executed_action=ModelAction(movement, index % 3 == 0),
        used_teacher=True,
        reward=0.0,
        frames=1,
        episode_frames=index + 1,
        terminated=False,
        truncated=False,
    )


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

    def test_full_epoch_visits_each_row_once_and_keeps_tail_and_labels(self) -> None:
        buffer = DaggerBuffer(capacity=7)
        buffer.extend(buffer_sample(index) for index in range(10))

        batches = list(buffer.iter_batches(3, rng=random.Random(7)))
        ids = [int(value) for batch in batches for value in batch.observations[:, 0]]

        self.assertEqual([len(batch.observations) for batch in batches], [3, 3, 1])
        self.assertCountEqual(ids, range(3, 10))
        self.assertEqual(len(set(ids)), 7)
        for batch in batches:
            self.assertEqual(batch.observations.dtype, torch.float32)
            self.assertEqual(batch.observations.device.type, "cpu")
            self.assertEqual(batch.teacher_actions.dtype, torch.int64)
            self.assertEqual(batch.teacher_safe_movements.dtype, torch.bool)
            for row, observation in enumerate(batch.observations):
                index = int(observation[0].item())
                self.assertEqual(batch.teacher_actions[row].tolist(), [index, int(index % 3 == 0)])
                self.assertTrue(batch.teacher_safe_movements[row, index])
                self.assertEqual(int(batch.teacher_safe_movements[row].sum()), 1)

    def test_full_epochs_are_reproducible_and_reshuffle(self) -> None:
        buffer = DaggerBuffer()
        buffer.extend(buffer_sample(index) for index in range(12))

        def order(rng: random.Random) -> list[int]:
            return [
                int(value)
                for batch in buffer.iter_batches(5, rng=rng, device="cpu")
                for value in batch.observations[:, 0]
            ]

        rng = random.Random(10)
        first = order(rng)
        second = order(rng)
        self.assertEqual(first, order(random.Random(10)))
        self.assertNotEqual(first, second)
        self.assertCountEqual(first, second)

    def test_empty_epochs_and_invalid_batch_sizes(self) -> None:
        buffer = DaggerBuffer()
        self.assertEqual(list(buffer.iter_batches(2, rng=random.Random(1))), [])
        for value in (True, 1.5, 0, -1):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                list(buffer.iter_batches(value, rng=random.Random(1)))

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

    def test_iteration_runs_full_epochs_after_random_updates_while_paused(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = DaggerBuffer()
        calls: list[int] = []
        metrics = ImitationMetrics(1.0, 0.5, 0.1, 0.4, 0.5, 0.8, 0.9)

        def update(*args: object, **kwargs: object) -> ImitationMetrics:
            self.assertTrue(session.paused)
            calls.append(len(args[2]))
            return metrics

        callback = mock.Mock(side_effect=lambda *_: self.assertTrue(session.paused))
        with mock.patch.object(dagger_module, "update_imitation", side_effect=update):
            result = run_dagger_iteration(
                env, model, EvasiveTeacher(), optimizer, buffer, features,
                horizon=5, beta=1.0, batch_size=2, update_steps=1,
                imitation_epochs=2, rng=random.Random(3), after_updates=callback,
            )

        self.assertEqual(calls, [2, 2, 2, 1, 2, 2, 1])
        self.assertEqual(len(result.updates), 7)
        callback.assert_called_once()
        self.assertEqual(callback.call_args.args[0].samples, result.rollout.samples)
        self.assertEqual(callback.call_args.args[1], result.updates)
        self.assertEqual(result.rollout.next_episode_frames, env.env.frames)
        self.assertFalse(session.paused)

    def test_iteration_preserves_frame_continuity_for_warmup_across_pauses(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        curriculum = TeacherCurriculum(CurriculumSpec())
        buffer = DaggerBuffer()
        rng = random.Random(3)
        first = run_dagger_iteration(
            env, model, EvasiveTeacher(), optimizer, buffer, features,
            horizon=2, beta=1.0, batch_size=2, update_steps=0, rng=rng,
        )
        curriculum.consume(first.rollout)
        restored = TeacherCurriculum.from_state_dict(curriculum.state_dict())
        self.assertTrue(restored.state_dict()["episode_teacher_only"])
        self.assertEqual(first.rollout.next_episode_frames, env.env.frames)
        second = run_dagger_iteration(
            env, model, EvasiveTeacher(), optimizer, buffer, first.next_features,
            horizon=2, beta=1.0, batch_size=2, update_steps=0, rng=rng,
        )
        restored.consume(second.rollout)
        first_sample = second.rollout.samples[0]
        self.assertEqual(
            first_sample.episode_frames - first_sample.frames,
            first.rollout.next_episode_frames,
        )
        self.assertTrue(restored.state_dict()["episode_teacher_only"])

    def test_one_teacher_keeps_cooldown_across_two_rollouts_pause_resume_and_stage_gap(self) -> None:
        class StageGapSession(FakeSession):
            stage_gap: bool = False
            stage_gaps: int = 0

            def snapshot(self) -> Snapshot:
                if self.stage_gap:
                    self.stage_gap = False
                    self.stage_gaps += 1
                    self._frame_value = 0
                    raise GameplayNotActive("the next stage has not loaded")
                return super().snapshot()

        snapshot = make_snapshot(
            player=(0.0, 400.0), power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        session = StageGapSession(snapshots=(snapshot,))
        env = self.make_env(session)
        features, _ = env.reset()
        teacher = EvasiveTeacher(EvasivePolicy(bomb_cooldown_frames=12))
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = DaggerBuffer()
        rng = random.Random(3)
        paused = []
        with mock.patch.object(teacher, "reset", wraps=teacher.reset) as reset_teacher:
            first = run_dagger_iteration(
                env, model, teacher, optimizer, buffer, features,
                horizon=1, beta=1.0, batch_size=1, update_steps=0, rng=rng,
                after_updates=lambda *_: paused.append(session.paused),
            )
            self.assertFalse(session.paused)
            session.stage_gap = True
            session._snapshots = [replace(snapshot, lives=3)]
            second = run_dagger_iteration(
                env, model, teacher, optimizer, buffer, first.next_features,
                horizon=12, beta=1.0, batch_size=1, update_steps=0, rng=rng,
                after_updates=lambda *_: paused.append(session.paused),
            )

        self.assertEqual([sample.teacher_action.bomb for sample in first.rollout.samples], [True])
        self.assertEqual(
            [sample.teacher_action.bomb for sample in second.rollout.samples],
            [False] * 11 + [True],
        )
        self.assertEqual(
            [sample.executed_action.bomb for sample in second.rollout.samples],
            [False] * 11 + [True],
        )
        self.assertEqual(first.rollout.next_episode_frames, 2)
        self.assertEqual([sample.frames for sample in second.rollout.samples], [1] * 12)
        self.assertEqual([sample.episode_frames for sample in second.rollout.samples], list(range(3, 15)))
        self.assertEqual(second.rollout.next_episode_frames, 15)
        self.assertEqual(env.env.frames, 15)
        self.assertEqual(session.stage_gaps, 1)
        self.assertEqual(env.raw_observation.snapshot.lives, 3)
        self.assertEqual(paused, [True, True])
        self.assertFalse(session.paused)
        self.assertEqual(session.inputs.count(Action.ESCAPE), 2)
        reset_teacher.assert_not_called()

    def test_epoch_failure_keeps_the_pause_and_skips_final_callback(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        metrics = ImitationMetrics(1.0, 0.5, 0.1, 0.4, 0.5, 0.8, 0.9)
        callback = mock.Mock()
        with mock.patch.object(
            dagger_module, "update_imitation",
            side_effect=(metrics, metrics, RuntimeError("epoch failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "epoch failed"):
                run_dagger_iteration(
                    env, model, EvasiveTeacher(), optimizer, DaggerBuffer(), features,
                    horizon=3, beta=1.0, batch_size=2, update_steps=1,
                    imitation_epochs=1, rng=random.Random(3), after_updates=callback,
                )

        callback.assert_not_called()
        self.assertTrue(session.paused)
        self.assertEqual(session.inputs[-1], Action.NONE)

    def test_final_callback_failure_after_epochs_keeps_the_pause(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        callback = mock.Mock(side_effect=RuntimeError("publish failed"))
        with self.assertRaisesRegex(RuntimeError, "publish failed"):
            run_dagger_iteration(
                env, model, EvasiveTeacher(), optimizer, DaggerBuffer(), features,
                horizon=1, beta=1.0, batch_size=2, update_steps=0,
                imitation_epochs=1, rng=random.Random(3), after_updates=callback,
            )

        callback.assert_called_once()
        self.assertTrue(session.paused)
        self.assertEqual(session.inputs[-1], Action.NONE)

    def test_invalid_epoch_counts_fail_before_collection(self) -> None:
        session = self.dangerous_session()
        env = self.make_env(session)
        features, _ = env.reset()
        model = ActorCritic(ModelSpec(features.size, hidden_sizes=(8,)))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for value in (True, 1.5, -1):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                run_dagger_iteration(
                    env, model, EvasiveTeacher(), optimizer, DaggerBuffer(), features,
                    horizon=1, beta=1.0, batch_size=1, update_steps=0,
                    imitation_epochs=value, rng=random.Random(3),
                )
        self.assertEqual(session.inputs, [])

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
