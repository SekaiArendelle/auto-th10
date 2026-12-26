import math
import unittest

from auto_th10 import EnemyLaser, Resource, ResourceKind
from fakes import make_bullet, make_enemy, make_snapshot, observe
from training.rl.features import FEATURE_SCHEMA_VERSION, FeatureSpec, MemoryFeatureEncoder


class FeatureSpecTests(unittest.TestCase):
    def test_size_describes_the_fixed_layout(self) -> None:
        spec = FeatureSpec(max_enemies=1, max_bullets=2, max_lasers=1, max_resources=1)

        self.assertEqual(spec.schema_version, FEATURE_SCHEMA_VERSION)
        empty_size = FeatureSpec(
            max_enemies=0,
            max_bullets=0,
            max_lasers=0,
            max_resources=0,
        ).size

        self.assertGreater(spec.size, empty_size)
        self.assertEqual(
            len(MemoryFeatureEncoder(spec).encode(observe(make_snapshot()))),
            spec.size,
        )

    def test_limits_must_be_non_negative_integers(self) -> None:
        with self.assertRaises(ValueError):
            FeatureSpec(max_bullets=-1)
        with self.assertRaises(TypeError):
            FeatureSpec(max_bullets=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FeatureSpec(max_bullets=True)
        with self.assertRaises(TypeError):
            FeatureSpec(schema_version=True)

    def test_unknown_schema_versions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FeatureSpec(schema_version=99)


class MemoryFeatureEncoderTests(unittest.TestCase):
    def test_encode_has_the_declared_size_and_bounded_finite_values(self) -> None:
        spec = FeatureSpec(max_enemies=1, max_bullets=1, max_lasers=1, max_resources=1)
        snapshot = make_snapshot(
            player=(50.0, 240.0),
            score=500_000,
            power=100,
            enemies=(make_enemy(-100.0, 30.0, size=20.0),),
            enemy_bullets=(make_bullet(60.0, 250.0, size=8.0, dx=2.0, dy=-4.0),),
            enemy_lasers=(EnemyLaser(40.0, 220.0, 10.0, 30.0, math.pi / 2.0),),
            resources=(Resource(70.0, 260.0, ResourceKind.FAITH),),
        )

        features = MemoryFeatureEncoder(spec).encode(observe(snapshot))

        self.assertEqual(len(features), spec.size)
        self.assertTrue(all(math.isfinite(value) for value in features))
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in features))

        expected = (
            0.25,
            0.0,
            1.0 / 3.0,
            0.5,
            1.0,
            0.4,
            0.0,
            1.0,
            0.5,
            0.5,
            0.5,
            0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -150.0 / 400.0,
            -210.0 / 480.0,
            20.0 / 400.0,
            20.0 / 480.0,
            1.0,
            10.0 / 400.0,
            10.0 / 480.0,
            8.0 / 400.0,
            8.0 / 480.0,
            2.0 / 16.0,
            -4.0 / 16.0,
            1.0 / 12.0,
            math.sqrt(180.0) / math.hypot(400.0, 480.0),
            1.0,
            1.0,
            -10.0 / 400.0,
            -20.0 / 480.0,
            10.0 / 400.0,
            30.0 / 480.0,
            1.0,
            0.0,
            1.0,
            20.0 / 400.0,
            20.0 / 480.0,
            1.0,
        )
        self.assertEqual(len(expected), len(features))
        for actual, wanted in zip(features, expected):
            self.assertAlmostEqual(actual, wanted)

    def test_entities_are_sorted_by_distance_and_truncated(self) -> None:
        spec = FeatureSpec(max_enemies=0, max_bullets=2, max_lasers=0, max_resources=0)
        snapshot = make_snapshot(
            player=(0.0, 240.0),
            enemy_bullets=(
                make_bullet(100.0, 240.0),
                make_bullet(10.0, 240.0),
                make_bullet(-20.0, 240.0),
            ),
        )

        features = MemoryFeatureEncoder(spec).encode(observe(snapshot))
        bullet_offset = FeatureSpec(
            max_enemies=0,
            max_bullets=0,
            max_lasers=0,
            max_resources=0,
        ).size

        self.assertAlmostEqual(features[bullet_offset], 10.0 / 400.0)
        self.assertEqual(features[bullet_offset + 9], 1.0)
        self.assertAlmostEqual(features[bullet_offset + 10], -20.0 / 400.0)
        self.assertEqual(features[bullet_offset + 19], 1.0)

    def test_missing_entities_are_zero_padded_with_a_clear_mask(self) -> None:
        spec = FeatureSpec(max_enemies=1, max_bullets=2, max_lasers=0, max_resources=0)
        snapshot = make_snapshot(enemy_bullets=(make_bullet(1.0, 2.0),))

        features = MemoryFeatureEncoder(spec).encode(observe(snapshot))
        bullet_offset = FeatureSpec(
            max_enemies=1,
            max_bullets=0,
            max_lasers=0,
            max_resources=0,
        ).size

        self.assertEqual(features[bullet_offset + 9], 1.0)
        self.assertEqual(features[bullet_offset + 10 : bullet_offset + 20], (0.0,) * 10)

    def test_lasers_are_ranked_by_their_body_instead_of_their_origin(self) -> None:
        spec = FeatureSpec(max_enemies=0, max_bullets=0, max_lasers=1, max_resources=0)
        snapshot = make_snapshot(
            player=(0.0, 200.0),
            enemy_lasers=(
                EnemyLaser(50.0, 200.0, 2.0, 2.0, math.pi / 2.0),
                EnemyLaser(0.0, 0.0, 8.0, 240.0, math.pi / 2.0),
            ),
        )

        features = MemoryFeatureEncoder(spec).encode(observe(snapshot))
        laser_offset = FeatureSpec(
            max_enemies=0,
            max_bullets=0,
            max_lasers=0,
            max_resources=0,
        ).size

        self.assertEqual(features[laser_offset], 0.0)
        self.assertAlmostEqual(features[laser_offset + 1], -200.0 / 480.0)

    def test_global_features_keep_counts_after_entity_truncation(self) -> None:
        spec = FeatureSpec(max_enemies=0, max_bullets=1, max_lasers=0, max_resources=0)
        one = MemoryFeatureEncoder(spec).encode(
            observe(make_snapshot(enemy_bullets=(make_bullet(1.0, 2.0),)))
        )
        many = MemoryFeatureEncoder(spec).encode(
            observe(
                make_snapshot(
                    enemy_bullets=(make_bullet(1.0, 2.0), make_bullet(3.0, 4.0))
                )
            )
        )

        self.assertGreater(many[9], one[9])

    def test_bomb_history_distinguishes_a_recent_bomb_from_a_ready_one(self) -> None:
        encoder = MemoryFeatureEncoder(
            FeatureSpec(
                max_enemies=0,
                max_bullets=0,
                max_lasers=0,
                max_resources=0,
            )
        )
        observation = observe(make_snapshot())

        never = encoder.encode(observation)
        recent = encoder.encode(observation, frames_since_bomb=0)
        ready = encoder.encode(observation, frames_since_bomb=240)

        self.assertEqual(never[7], 1.0)
        self.assertEqual(recent[7], -1.0)
        self.assertEqual(ready[7], 1.0)

    def test_action_history_and_bomb_cooldown_are_explicit_features(self) -> None:
        spec = FeatureSpec(
            max_enemies=0, max_bullets=0, max_lasers=0, max_resources=0
        )
        observation = observe(make_snapshot(power=20))

        recent = MemoryFeatureEncoder(spec).encode(
            observation,
            frames_since_bomb=0,
            previous_movement=3,
            frames_since_movement_change=60,
        )

        self.assertEqual(recent[4], 0.0)
        self.assertEqual(sum(recent[12:29]), 1.0)
        self.assertEqual(recent[15], 1.0)
        self.assertEqual(recent[29], 0.5)

    def test_threatening_bullets_are_kept_ahead_of_nearer_safe_ones(self) -> None:
        spec = FeatureSpec(
            max_enemies=0, max_bullets=1, max_lasers=0, max_resources=0
        )
        snapshot = make_snapshot(
            player=(0.0, 240.0),
            enemy_bullets=(
                make_bullet(5.0, 240.0, dx=5.0, dy=0.0),
                make_bullet(100.0, 240.0, dx=-10.0, dy=0.0),
            ),
        )

        features = MemoryFeatureEncoder(spec).encode(observe(snapshot))

        self.assertAlmostEqual(features[spec.global_size], 100.0 / 400.0)
        self.assertEqual(features[spec.global_size + 8], 1.0)

    def test_bomb_history_rejects_invalid_ages(self) -> None:
        encoder = MemoryFeatureEncoder()
        observation = observe(make_snapshot())

        with self.assertRaises(ValueError):
            encoder.encode(observation, frames_since_bomb=-1)
        with self.assertRaises(TypeError):
            encoder.encode(observation, frames_since_bomb=True)


if __name__ == "__main__":
    unittest.main()
