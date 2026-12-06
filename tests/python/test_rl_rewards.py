import math
import unittest

from auto_th10 import Action
from fakes import make_snapshot
from training.rl.rewards import RewardSpec, memory_reward


class RewardSpecTests(unittest.TestCase):
    def test_default_mode_preserves_existing_positional_arguments(self) -> None:
        spec = RewardSpec(0.002, 2_000_000.0)

        self.assertEqual(spec.mode, "shaped")
        self.assertEqual(spec.survival_per_frame, 0.002)
        self.assertEqual(spec.score_scale, 2_000_000.0)

    def test_only_score_and_shaped_modes_are_accepted(self) -> None:
        for mode in ("score", "shaped"):
            with self.subTest(mode=mode):
                self.assertEqual(RewardSpec(mode=mode).mode, mode)
        for mode in ("", "Score", "SHAPED", "other"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "mode"):
                RewardSpec(mode=mode)
        for mode in (None, True, 1, [], {}):
            with self.subTest(mode=mode), self.assertRaisesRegex(TypeError, "mode"):
                RewardSpec(mode=mode)

    def test_score_scale_must_be_positive_finite_and_numeric_in_both_modes(
        self,
    ) -> None:
        for mode in ("score", "shaped"):
            for scale in (0.0, -1.0, math.inf, -math.inf, math.nan):
                with (
                    self.subTest(mode=mode, scale=scale),
                    self.assertRaisesRegex(ValueError, "score_scale"),
                ):
                    RewardSpec(mode=mode, score_scale=scale)
            for scale in (True, "1000000", None):
                with (
                    self.subTest(mode=mode, scale=scale),
                    self.assertRaisesRegex(TypeError, "score_scale"),
                ):
                    RewardSpec(mode=mode, score_scale=scale)

    def test_invalid_scales_and_penalties_are_rejected(self) -> None:
        for mode in ("score", "shaped"):
            for kwargs in (
                {"survival_per_frame": -0.1},
                {"score_scale": 0.0},
                {"score_clip": -1.0},
                {"life_lost_penalty": math.inf},
                {"invalid_bomb_penalty": True},
            ):
                with (
                    self.subTest(mode=mode, kwargs=kwargs),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    RewardSpec(mode=mode, **kwargs)


class MemoryRewardTests(unittest.TestCase):
    def test_score_rewards_telescope_to_the_total_score_change(self) -> None:
        scores = (123_000, 5_123_000, 4_123_000, 4_133_000, 12_123_000)
        spec = RewardSpec(mode="score", score_scale=2_000_000.0)
        rewards = [
            memory_reward(
                make_snapshot(score=previous),
                make_snapshot(score=current),
                Action.NONE,
                frames=frames,
                spec=spec,
            ).total
            for frames, (previous, current) in enumerate(
                zip(scores, scores[1:]), start=1
            )
        ]

        self.assertAlmostEqual(
            sum(rewards), (scores[-1] - scores[0]) / spec.score_scale
        )

    def test_score_mode_does_not_clip_large_gains(self) -> None:
        reward = memory_reward(
            make_snapshot(score=100),
            make_snapshot(score=10_000_100),
            Action.NONE,
            frames=1,
            spec=RewardSpec(mode="score"),
        )

        self.assertEqual(reward.score, 10.0)
        self.assertEqual(reward.total, 10.0)

    def test_score_mode_preserves_negative_deltas(self) -> None:
        reward = memory_reward(
            make_snapshot(score=3_000_000),
            make_snapshot(score=1_000_000),
            Action.NONE,
            frames=1,
            spec=RewardSpec(mode="score"),
        )

        self.assertEqual(reward.score, -2.0)
        self.assertEqual(reward.total, -2.0)

    def test_score_mode_ignores_survival_death_and_invalid_bombs(self) -> None:
        spec = RewardSpec(mode="score")
        for current in (
            make_snapshot(score=250_000, lives=3),
            make_snapshot(score=250_000, lives=2),
            make_snapshot(score=250_000, lives=-1, game_over=True),
        ):
            for power in (0, 20):
                with self.subTest(current=current, power=power):
                    reward = memory_reward(
                        make_snapshot(lives=3, power=power),
                        current,
                        Action.BOMB,
                        frames=60,
                        spec=spec,
                        bomb_allowed=False,
                    )

                    self.assertEqual(reward.survival, 0.0)
                    self.assertEqual(reward.life, 0.0)
                    self.assertEqual(reward.invalid_bomb, 0.0)
                    self.assertEqual(reward.game_over, 0.0)
                    self.assertEqual(reward.total, 0.25)

    def test_score_mode_still_validates_transition_arguments(self) -> None:
        for kwargs, error in (
            ({"action": Action.NONE, "frames": 0}, ValueError),
            ({"action": Action.NONE, "frames": -1}, ValueError),
            ({"action": Action.NONE, "frames": True}, TypeError),
            ({"action": Action.NONE, "frames": 1.5}, TypeError),
            ({"action": True, "frames": 1}, TypeError),
            ({"action": 1.5, "frames": 1}, TypeError),
            ({"action": Action.NONE, "frames": 1, "bomb_allowed": 1}, TypeError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                memory_reward(
                    make_snapshot(),
                    make_snapshot(),
                    spec=RewardSpec(mode="score"),
                    **kwargs,
                )

    def test_bomb_during_cooldown_is_invalid_even_with_enough_power(self) -> None:
        snapshot = make_snapshot(power=20)

        reward = memory_reward(
            snapshot,
            snapshot,
            Action.BOMB,
            frames=1,
            bomb_allowed=False,
        )

        self.assertEqual(reward.invalid_bomb, -RewardSpec().invalid_bomb_penalty)

    def test_reward_terms_are_independently_visible(self) -> None:
        reward = memory_reward(
            make_snapshot(score=100, lives=3, power=0),
            make_snapshot(score=700, lives=2),
            Action.RIGHT | Action.BOMB,
            frames=4,
        )

        self.assertAlmostEqual(reward.survival, 0.004)
        self.assertAlmostEqual(reward.score, 0.0006)
        self.assertEqual(reward.life, -2.0)
        self.assertEqual(reward.invalid_bomb, -2.0)
        self.assertEqual(reward.game_over, 0.0)
        self.assertAlmostEqual(reward.total, -3.9954)

    def test_score_gain_is_clipped_and_score_loss_is_not_punished(self) -> None:
        clipped = memory_reward(
            make_snapshot(score=0),
            make_snapshot(score=50_000),
            Action.NONE,
            frames=1,
        )
        reset = memory_reward(
            make_snapshot(score=5000), make_snapshot(score=0), Action.NONE, frames=1
        )

        self.assertEqual(clipped.score, 0.01)
        self.assertEqual(reset.score, 0.0)

    def test_game_over_replaces_survival_and_is_only_penalized_once(self) -> None:
        first = memory_reward(
            make_snapshot(),
            make_snapshot(lives=-1, game_over=True),
            Action.NONE,
            frames=1,
        )
        repeated = memory_reward(
            make_snapshot(lives=-1, game_over=True),
            make_snapshot(lives=-1, game_over=True),
            Action.NONE,
            frames=1,
        )

        self.assertEqual(first.survival, 0.0)
        self.assertEqual(first.game_over, -3.0)
        self.assertEqual(repeated.game_over, 0.0)

    def test_only_a_bomb_request_without_enough_power_is_penalized(self) -> None:
        invalid = memory_reward(
            make_snapshot(power=19),
            make_snapshot(power=19),
            Action.BOMB,
            frames=1,
        )
        valid = memory_reward(
            make_snapshot(power=20),
            make_snapshot(power=0),
            Action.BOMB,
            frames=1,
        )

        self.assertEqual(invalid.invalid_bomb, -2.0)
        self.assertEqual(valid.invalid_bomb, 0.0)

    def test_frames_must_be_a_positive_integer(self) -> None:
        for frames in (0, -1):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                memory_reward(make_snapshot(), make_snapshot(), Action.NONE, frames=frames)
        for frames in (True, 1.5):
            with self.subTest(frames=frames), self.assertRaises(TypeError):
                memory_reward(make_snapshot(), make_snapshot(), Action.NONE, frames=frames)


if __name__ == "__main__":
    unittest.main()
