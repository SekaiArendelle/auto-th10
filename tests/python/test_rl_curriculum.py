import copy
import json
import unittest
from dataclasses import FrozenInstanceError, replace

import numpy as np

from training.rl.actions import ModelAction
from training.rl.curriculum import CurriculumSpec, TeacherCurriculum
from training.rl.dagger import DaggerRollout, DaggerSample


def make_rollout(
    count: int = 4,
    *,
    start_frame: int = 0,
    danger: bool = True,
    teacher_bomb: bool = True,
    learner_bomb: bool | None = None,
    learner_movement: int | None = None,
    used_teacher: bool = True,
    terminated: bool = False,
    truncated: bool = False,
    boundary_terminal: bool = False,
    safe_movements: tuple[bool, ...] | None = None,
) -> DaggerRollout:
    teacher_action = ModelAction(1 if danger else 0, teacher_bomb)
    learner_action = ModelAction(
        teacher_action.movement if learner_movement is None else learner_movement,
        teacher_bomb if learner_bomb is None else learner_bomb,
    )
    if safe_movements is None:
        safe_movements = tuple(
            movement == teacher_action.movement or not danger for movement in range(17)
        )
    features = np.zeros(1, dtype=np.float32)
    samples = tuple(
        DaggerSample(
            features=features,
            teacher_action=teacher_action,
            teacher_safe_movements=safe_movements,
            learner_action=learner_action,
            executed_action=teacher_action if used_teacher else learner_action,
            used_teacher=used_teacher,
            reward=0.0,
            frames=1,
            episode_frames=start_frame + index + 1,
            terminated=terminated and not boundary_terminal and index == count - 1,
            truncated=truncated and index == count - 1,
        )
        for index in range(count)
    )
    return DaggerRollout(
        samples=samples,
        next_features=features,
        terminated=terminated,
        truncated=truncated,
        boundary_reward=0.0,
        boundary_frames=int(boundary_terminal),
        episode_frames=start_frame + count + int(boundary_terminal),
    )


def small_spec(**overrides: object) -> CurriculumSpec:
    spec = CurriculumSpec(
        warmup_episodes=1,
        warmup_samples=4,
        min_validation_samples=4,
        min_danger_samples=2,
        min_bomb_positives=2,
        validation_window=2,
        required_passes=2,
        beta_decay=0.5,
        beta_min=0.25,
    )
    return replace(spec, **overrides)


class CurriculumTests(unittest.TestCase):
    def test_defaults_require_a_complete_episode_and_substantial_rare_evidence(self) -> None:
        spec = CurriculumSpec()
        self.assertGreaterEqual(spec.warmup_episodes, 1)
        self.assertEqual(spec.warmup_samples, 60_000)
        self.assertEqual(spec.beta_min, 0.05)
        self.assertEqual(spec.min_bomb_positives, 20)
        self.assertGreater(spec.min_danger_samples, 0)
        self.assertGreater(spec.required_passes, 1)
        with self.assertRaises(FrozenInstanceError):
            spec.beta_min = 0.0
        curriculum = TeacherCurriculum()
        self.assertEqual(curriculum.beta, 1.0)
        self.assertFalse(curriculum.warmup_complete)
        self.assertFalse(curriculum.ready_for_ppo)
        self.assertIsNone(curriculum.validation["bomb_recall"])

    def test_no_handoff_before_a_complete_teacher_episode(self) -> None:
        curriculum = TeacherCurriculum(small_spec(required_passes=1))
        for index in range(8):
            curriculum.consume(make_rollout(start_frame=index * 4))
        self.assertEqual(curriculum.warmup_teacher_samples, 32)
        self.assertEqual(curriculum.warmup_episodes, 0)
        self.assertEqual(curriculum.pass_streak, 0)
        self.assertEqual(curriculum.beta, 1.0)
        self.assertFalse(curriculum.ready_for_ppo)

        curriculum.consume(make_rollout(start_frame=32, terminated=True))
        self.assertEqual(curriculum.warmup_episodes, 1)
        self.assertTrue(curriculum.warmup_complete)
        self.assertEqual(curriculum.beta, 0.5)

    def test_sample_minimum_is_independent_of_completed_episodes(self) -> None:
        curriculum = TeacherCurriculum(small_spec(required_passes=1))
        curriculum.consume(make_rollout(1, terminated=True))
        self.assertEqual(curriculum.warmup_episodes, 1)
        self.assertFalse(curriculum.warmup_complete)
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout(2))
        self.assertFalse(curriculum.warmup_complete)
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout(1, start_frame=2))
        self.assertTrue(curriculum.warmup_complete)
        self.assertEqual(curriculum.warmup_teacher_samples, 4)

    def test_partial_mixed_and_truncated_episodes_do_not_count(self) -> None:
        for scenario in ("partial", "mixed", "truncated", "wrong_execution"):
            with self.subTest(scenario=scenario):
                curriculum = TeacherCurriculum(small_spec())
                if scenario == "partial":
                    curriculum.consume(make_rollout(start_frame=100, terminated=True))
                elif scenario == "mixed":
                    curriculum.consume(make_rollout(used_teacher=False))
                    curriculum.consume(make_rollout(start_frame=4, terminated=True))
                elif scenario == "truncated":
                    curriculum.consume(make_rollout(truncated=True))
                else:
                    rollout = make_rollout(terminated=True)
                    wrong = replace(rollout.samples[0], executed_action=ModelAction(2, False))
                    curriculum.consume(replace(rollout, samples=(wrong,) + rollout.samples[1:]))
                self.assertEqual(curriculum.warmup_episodes, 0)
                self.assertFalse(curriculum.warmup_complete)
                self.assertEqual(curriculum.beta, 1.0)
                curriculum.consume(make_rollout(terminated=True))
                self.assertTrue(curriculum.warmup_complete)

    def test_terminal_pause_or_resume_boundary_completes_the_teacher_episode(self) -> None:
        curriculum = TeacherCurriculum(small_spec())
        curriculum.consume(make_rollout())
        curriculum.consume(make_rollout(start_frame=4, terminated=True, boundary_terminal=True))
        self.assertEqual(curriculum.warmup_episodes, 1)
        self.assertTrue(curriculum.warmup_complete)

    def test_pure_teacher_execution_still_validates_the_recorded_learner(self) -> None:
        curriculum = TeacherCurriculum(small_spec(required_passes=1))
        curriculum.consume(make_rollout(learner_movement=2, learner_bomb=False, terminated=True))
        self.assertTrue(curriculum.warmup_complete)
        self.assertEqual(curriculum.validation["preferred_accuracy"], 0.0)
        self.assertEqual(curriculum.validation["safe_accuracy"], 0.0)
        self.assertEqual(curriculum.validation["bomb_recall"], 0.0)
        self.assertEqual(curriculum.beta, 1.0)

    def test_missing_bomb_labels_never_pass_even_with_perfect_movement(self) -> None:
        curriculum = TeacherCurriculum(small_spec(warmup_episodes=0, warmup_samples=0))
        for _ in range(12):
            curriculum.consume(make_rollout(teacher_bomb=False))
        self.assertEqual(curriculum.validation["preferred_accuracy"], 1.0)
        self.assertEqual(curriculum.validation["safe_accuracy"], 1.0)
        self.assertIsNone(curriculum.validation["bomb_recall"])
        self.assertEqual(curriculum.beta, 1.0)
        self.assertFalse(curriculum.ready_for_ppo)

    def test_only_safe_stationary_scenes_cannot_pass(self) -> None:
        curriculum = TeacherCurriculum(small_spec(warmup_episodes=0, warmup_samples=0))
        for _ in range(12):
            curriculum.consume(make_rollout(danger=False))
        self.assertEqual(curriculum.validation["preferred_accuracy"], 1.0)
        self.assertEqual(curriculum.validation["bomb_recall"], 1.0)
        self.assertEqual(curriculum.validation["danger_samples"], 0)
        self.assertIsNone(curriculum.validation["safe_accuracy"])
        self.assertEqual(curriculum.beta, 1.0)
        self.assertFalse(curriculum.ready_for_ppo)

    def test_easy_states_cannot_dilute_danger_or_bomb_mistakes(self) -> None:
        for mistake in ("movement", "bomb"):
            with self.subTest(mistake=mistake):
                curriculum = TeacherCurriculum(small_spec(
                    warmup_episodes=0, warmup_samples=0, required_passes=1,
                ))
                easy = make_rollout(1_000, danger=False, teacher_bomb=False)
                hard = make_rollout(
                    2, start_frame=1_000,
                    learner_movement=2 if mistake == "movement" else 1,
                    learner_bomb=mistake != "bomb",
                )
                curriculum.consume(replace(hard, samples=easy.samples + hard.samples))
                self.assertGreater(curriculum.validation["preferred_accuracy"], 0.99)
                failed_rate = "safe_accuracy" if mistake == "movement" else "bomb_recall"
                self.assertEqual(curriculum.validation[failed_rate], 0.0)
                self.assertEqual(curriculum.beta, 1.0)

    def test_preferred_action_is_required_even_if_an_alternative_is_safe(self) -> None:
        curriculum = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0, required_passes=1,
        ))
        safe = tuple(index in (1, 2) for index in range(17))
        curriculum.consume(make_rollout(learner_movement=2, safe_movements=safe))
        self.assertEqual(curriculum.validation["safe_accuracy"], 1.0)
        self.assertEqual(curriculum.validation["preferred_accuracy"], 0.0)
        self.assertEqual(curriculum.beta, 1.0)

    def test_explicit_fractional_thresholds_accept_the_boundary(self) -> None:
        spec = small_spec(
            warmup_episodes=0, warmup_samples=0, required_passes=1,
            preferred_accuracy=0.75, safe_accuracy=0.75, bomb_recall=0.75,
        )
        good = make_rollout(3)
        wrong = make_rollout(1, start_frame=3, learner_movement=2, learner_bomb=False)
        rollout = replace(wrong, samples=good.samples + wrong.samples)
        passing = TeacherCurriculum(spec)
        passing.consume(rollout)
        self.assertEqual(passing.beta, 0.5)
        for name in ("preferred_accuracy", "safe_accuracy", "bomb_recall"):
            failing = TeacherCurriculum(replace(spec, **{name: 0.76}))
            failing.consume(rollout)
            self.assertEqual(failing.beta, 1.0)

    def test_passing_streak_decays_beta_and_requires_a_fresh_final_gate(self) -> None:
        curriculum = TeacherCurriculum(small_spec())
        curriculum.consume(make_rollout(terminated=True))
        self.assertEqual(curriculum.pass_streak, 1)
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout())
        self.assertEqual(curriculum.beta, 0.5)
        self.assertEqual(curriculum.pass_streak, 0)
        self.assertEqual(curriculum.validation["samples"], 0)
        for _ in range(2):
            curriculum.consume(make_rollout())
        self.assertEqual(curriculum.beta, 0.25)
        self.assertFalse(curriculum.ready_for_ppo)
        curriculum.consume(make_rollout())
        self.assertFalse(curriculum.ready_for_ppo)
        curriculum.consume(make_rollout())
        self.assertTrue(curriculum.ready_for_ppo)

        curriculum.consume(make_rollout(learner_bomb=False))
        self.assertFalse(curriculum.ready_for_ppo)
        self.assertEqual(curriculum.beta, 0.25)
        self.assertEqual(curriculum.pass_streak, 0)

    def test_failed_round_resets_consecutive_passes_and_holds_beta(self) -> None:
        curriculum = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0, validation_window=1,
        ))
        curriculum.consume(make_rollout())
        self.assertEqual(curriculum.pass_streak, 1)
        curriculum.consume(make_rollout(learner_movement=2))
        self.assertEqual(curriculum.pass_streak, 0)
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout())
        self.assertEqual(curriculum.pass_streak, 1)
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout())
        self.assertEqual(curriculum.beta, 0.5)

    def test_rare_bombs_accumulate_across_rollouts_but_old_labels_expire(self) -> None:
        curriculum = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0, min_validation_samples=3,
            min_danger_samples=3, min_bomb_positives=3, validation_window=3,
            required_passes=1, beta_min=0.5,
        ))
        curriculum.consume(make_rollout(1))
        curriculum.consume(make_rollout(1))
        self.assertEqual(curriculum.beta, 1.0)
        curriculum.consume(make_rollout(1))
        self.assertEqual(curriculum.beta, 0.5)
        self.assertFalse(curriculum.ready_for_ppo)
        for _ in range(3):
            curriculum.consume(make_rollout(1, teacher_bomb=False))
        self.assertIsNone(curriculum.validation["bomb_recall"])
        self.assertFalse(curriculum.ready_for_ppo)
        for _ in range(3):
            curriculum.consume(make_rollout(1))
        self.assertTrue(curriculum.ready_for_ppo)
        for _ in range(3):
            curriculum.consume(make_rollout(1, teacher_bomb=False))
        self.assertEqual(curriculum.validation["bomb_positives"], 0)
        self.assertFalse(curriculum.ready_for_ppo)

    def test_independent_minimum_counts_are_required(self) -> None:
        for gate in ("min_validation_samples", "min_danger_samples", "min_bomb_positives"):
            with self.subTest(gate=gate):
                curriculum = TeacherCurriculum(small_spec(
                    warmup_episodes=0, warmup_samples=0, required_passes=1,
                    **{gate: 9},
                ))
                curriculum.consume(make_rollout())
                curriculum.consume(make_rollout())
                self.assertEqual(curriculum.beta, 1.0)
                self.assertEqual(curriculum.pass_streak, 0)

    def test_mid_episode_resume_preserves_warmup_and_validation(self) -> None:
        original = TeacherCurriculum(small_spec(warmup_episodes=2, warmup_samples=8))
        original.consume(make_rollout())
        restored = TeacherCurriculum.from_state_dict(json.loads(json.dumps(original.state_dict())))
        self.assertEqual(original.state_dict(), restored.state_dict())
        for rollout in (
            make_rollout(start_frame=4, terminated=True),
            make_rollout(terminated=True),
            make_rollout(),
            make_rollout(),
        ):
            original.consume(rollout)
            restored.consume(rollout)
            self.assertEqual(original.state_dict(), restored.state_dict())
        self.assertTrue(restored.warmup_complete)
        self.assertEqual(restored.warmup_episodes, 2)

    def test_unknown_frame_gaps_cannot_complete_a_teacher_episode_after_restore(self) -> None:
        original = TeacherCurriculum(small_spec())
        original.consume(make_rollout())
        restored = TeacherCurriculum.from_state_dict(original.state_dict())
        restored.consume(make_rollout(start_frame=100, terminated=True))
        self.assertEqual(restored.warmup_episodes, 0)
        self.assertFalse(restored.warmup_complete)
        self.assertEqual(restored.beta, 1.0)

    def test_verified_boundary_frames_allow_a_continuous_teacher_episode(self) -> None:
        original = TeacherCurriculum(small_spec())
        first = replace(make_rollout(), next_episode_frames=6)
        original.consume(first)
        restored = TeacherCurriculum.from_state_dict(original.state_dict())
        restored.consume(make_rollout(start_frame=6, terminated=True))
        self.assertEqual(restored.warmup_episodes, 1)
        self.assertTrue(restored.warmup_complete)

    def test_restart_after_restore_discards_an_incomplete_mixed_episode(self) -> None:
        original = TeacherCurriculum(small_spec())
        original.consume(make_rollout(used_teacher=False))
        restored = TeacherCurriculum.from_state_dict(original.state_dict())
        restored.consume(make_rollout(terminated=True))
        self.assertEqual(restored.warmup_episodes, 1)
        self.assertTrue(restored.warmup_complete)

    def test_ready_and_partial_pass_states_round_trip_without_aliasing(self) -> None:
        original = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0, beta_min=1.0,
        ))
        original.consume(make_rollout())
        restored = TeacherCurriculum.from_state_dict(original.state_dict())
        self.assertEqual(restored.pass_streak, 1)
        self.assertFalse(restored.ready_for_ppo)
        restored.consume(make_rollout())
        self.assertTrue(restored.ready_for_ppo)
        self.assertFalse(original.ready_for_ppo)
        state = json.loads(json.dumps(restored.state_dict()))
        ready = TeacherCurriculum.from_state_dict(state)
        self.assertTrue(ready.ready_for_ppo)
        state["validation"][0]["samples"] = 0
        self.assertEqual(ready.validation["samples"], 8)

    def test_state_rejects_malformed_or_inconsistent_values(self) -> None:
        base = TeacherCurriculum(small_spec()).state_dict()
        mutations = (
            ("version", True), ("version", 2), ("beta", float("nan")),
            ("beta", True), ("beta", 0.1), ("beta", 0.5),
            ("warmup_teacher_samples", -1), ("warmup_teacher_samples", True),
            ("warmup_episodes", 1), ("episode_teacher_only", 1),
            ("episode_frames", 10), ("pass_streak", 1),
            ("validation", {}), ("validation", [{}, {}, {}]),
        )
        for name, value in mutations:
            state = copy.deepcopy(base)
            state[name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                TeacherCurriculum.from_state_dict(state)
        for state in (None, {}, {**base, "extra": 0}):
            with self.subTest(state=state), self.assertRaises(ValueError):
                TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        del state["spec"]["min_bomb_positives"]
        with self.assertRaises(ValueError):
            TeacherCurriculum.from_state_dict(state)

    def test_state_rejects_impossible_validation_and_unearned_passes(self) -> None:
        original = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0,
        ))
        original.consume(make_rollout())
        base = original.state_dict()
        for key, value in (
            ("samples", 0), ("preferred_correct", 5), ("danger_samples", 5),
            ("safe_correct", -1), ("bomb_positives", True),
            ("bomb_true_positives", 5), ("bomb_predictions", 0),
        ):
            state = copy.deepcopy(base)
            state["validation"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        state["validation"][0]["bomb_true_positives"] = 0
        with self.assertRaises(ValueError):
            TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        state["validation"][0]["bomb_true_positives"] = 0
        state["validation"][0]["bomb_predictions"] = 0
        with self.assertRaisesRegex(ValueError, "lacks passing validation"):
            TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        state["pass_streak"] = 2
        with self.assertRaisesRegex(ValueError, "has not decayed beta"):
            TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        state["pass_streak"] = 3
        with self.assertRaises(ValueError):
            TeacherCurriculum.from_state_dict(state)
        state = copy.deepcopy(base)
        state["episode_teacher_only"] = True
        with self.assertRaises(ValueError):
            TeacherCurriculum.from_state_dict(state)

    def test_restored_streak_cannot_exceed_the_untrimmed_passing_history(self) -> None:
        spec = small_spec(
            warmup_episodes=0, warmup_samples=0, beta_min=1.0,
            validation_window=5, required_passes=3,
        )
        controller = TeacherCurriculum(spec)
        controller.consume(make_rollout())
        state = controller.state_dict()
        state["pass_streak"] = 3
        with self.assertRaisesRegex(ValueError, "exceeds validation history"):
            TeacherCurriculum.from_state_dict(state)

        controller = TeacherCurriculum(replace(spec, min_validation_samples=8))
        controller.consume(make_rollout())
        controller.consume(make_rollout())
        self.assertEqual(controller.pass_streak, 1)
        state = controller.state_dict()
        state["pass_streak"] = 2
        with self.assertRaisesRegex(ValueError, "exceeds validation history"):
            TeacherCurriculum.from_state_dict(state)

    def test_restored_streak_may_exceed_a_full_rolling_window(self) -> None:
        controller = TeacherCurriculum(small_spec(
            warmup_episodes=0, warmup_samples=0, beta_min=1.0,
            validation_window=1, required_passes=3,
        ))
        for _ in range(3):
            controller.consume(make_rollout())
        restored = TeacherCurriculum.from_state_dict(controller.state_dict())
        self.assertEqual(restored.pass_streak, 3)
        self.assertTrue(restored.ready_for_ppo)

    def test_invalid_specs_are_rejected(self) -> None:
        for name, value in (
            ("warmup_episodes", -1), ("warmup_samples", True),
            ("preferred_accuracy", float("inf")), ("safe_accuracy", -0.1),
            ("bomb_recall", 1.1), ("min_validation_samples", 0),
            ("min_danger_samples", 0), ("min_bomb_positives", 0),
            ("validation_window", 1.5), ("required_passes", True),
            ("beta_decay", 1.0), ("beta_decay", 0.0), ("beta_min", 0.0),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                replace(CurriculumSpec(), **{name: value})

    def test_malformed_rollout_does_not_partially_mutate_state(self) -> None:
        curriculum = TeacherCurriculum(small_spec())
        before = curriculum.state_dict()
        rollout = make_rollout()
        bad = replace(rollout.samples[-1], teacher_safe_movements=(False,) * 17)
        with self.assertRaises(ValueError):
            curriculum.consume(replace(rollout, samples=rollout.samples[:-1] + (bad,)))
        self.assertEqual(curriculum.state_dict(), before)
        with self.assertRaises(ValueError):
            curriculum.consume(replace(rollout, samples=()))


if __name__ == "__main__":
    unittest.main()
