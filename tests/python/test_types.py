import math
import unittest
from ctypes import c_float
from dataclasses import replace

from auto_th import EnemyLaser, Point
from auto_th10 import Resource, ResourceKind, Snapshot
from training import dodging


class SnapshotTests(unittest.TestCase):
    def test_snapshot_from_native(self) -> None:
        snapshot = Snapshot.from_native(
            {
                "player": (1.0, 2.0),
                "score": 100,
                "power": 20,
                "lives": 2,
                "game_over": False,
                "cleared": True,
                "enemies": [(3.0, 4.0, 5.0, 6.0)],
                "enemy_bullets": [(7.0, 8.0, 9.0, 10.0, 0.5, -0.5)],
                "enemy_lasers": [(11.0, 12.0, 13.0, 14.0, 1.5)],
                "resources": [(15.0, 16.0, 4), (17.0, 18.0, 999)],
            }
        )

        self.assertTrue(snapshot.cleared)
        self.assertEqual(snapshot.player.x, 1.0)
        self.assertEqual(snapshot.enemies[0].width, 5.0)
        self.assertEqual(snapshot.enemy_bullets[0].dy, -0.5)
        self.assertEqual(snapshot.enemy_lasers[0].radian, 1.5)
        power, other = snapshot.resources
        self.assertEqual(power, Resource(15.0, 16.0, ResourceKind.LARGE_POWER))
        self.assertIs(power.kind, ResourceKind.LARGE_POWER)
        self.assertIs(other.kind, ResourceKind.UNKNOWN)
        self.assertEqual(other.raw_kind, 999)
        self.assertFalse(other.is_power)

    def test_laser_projection_width_threshold(self) -> None:
        for width in (16.0, 31.999, 32.0, 32.001, 96.0):
            with self.subTest(width=width):
                laser = EnemyLaser(10.0, 20.0, width, 100.0, 0.75)
                snapshot = Snapshot(Point(0.0, 200.0), 100, 20, 2, False, (), (), (laser,), ())
                original = replace(snapshot)

                observation = snapshot.to_observation()

                expected = max(width, 2 * (width - (width + 16) / 3)) if width >= 32 else width
                self.assertAlmostEqual(observation.enemy_lasers[0].width, expected)
                self.assertEqual(observation.enemy_lasers[0], replace(laser, width=expected))
                if width <= 32:
                    self.assertIs(observation.enemy_lasers[0], laser)
                else:
                    self.assertGreater(observation.enemy_lasers[0].width, width)
                self.assertEqual(snapshot, original)
                self.assertIs(snapshot.enemy_lasers[0], laser)
                self.assertEqual(snapshot.to_observation(), observation)
                self.assertIs(observation.enemies, snapshot.enemies)
                self.assertIs(observation.enemy_bullets, snapshot.enemy_bullets)

    def test_wide_laser_encloses_native_float_rounding(self) -> None:
        width = 106.0
        native_half = c_float(width - (width + 16) * c_float(1 / 3).value).value / 2
        ideal_half = (width - (width + 16) / 3) / 2
        self.assertGreater(native_half, ideal_half)
        laser = EnemyLaser(0.0, 200.0, width, 100.0, 0.0)
        snapshot = Snapshot(Point(50.0, 200.0 + native_half), 100, 20, 2, False, (), (), (laser,), ())
        observation = snapshot.to_observation()
        self.assertGreaterEqual(observation.enemy_lasers[0].width / 4, native_half)
        paths = dodging.laser_paths(observation, (), 0, 1, 0.0)
        self.assertTrue(dodging.beam_hit(paths, 50.0, 200.0 + native_half, 1, 0.0))
        self.assertEqual(snapshot.enemy_lasers[0].width, width)

    def test_wide_laser_projection_detects_native_transverse_band(self) -> None:
        # Native timed w=96 has half-width 29 1/3, not the raw policy's 24.
        native_half_width = (96.0 - (96.0 + 16.0) / 3.0) / 2.0
        self.assertAlmostEqual(native_half_width, 29.333333333333332)
        self.assertLess(24.0, 29.0)
        self.assertLess(29.0, native_half_width)
        for radian, player in ((0.0, (50.0, 229.0)), (math.pi / 2, (-29.0, 250.0))):
            with self.subTest(radian=radian):
                native = {
                    "player": player, "score": 100, "power": 20, "lives": 2,
                    "game_over": False, "cleared": False,
                    "enemies": [(3.0, 4.0, 5.0, 6.0)],
                    "enemy_bullets": [(7.0, 8.0, 9.0, 10.0, 0.5, -0.5)],
                    "enemy_lasers": [(0.0, 200.0, 96.0, 100.0, radian)],
                    "resources": [(15.0, 16.0, 4)],
                }
                snapshot = Snapshot.from_native(native)
                original = replace(snapshot)
                raw_lasers = snapshot.enemy_lasers
                observation = snapshot.to_observation()
                raw_observation = replace(observation, enemy_lasers=raw_lasers)
                self.assertAlmostEqual(observation.enemy_lasers[0].width / 4, native_half_width)

                # Both shared collision routes consume the projected width;
                # no margin or player radius hides the raw-width regression.
                for frame, expected in ((raw_observation, 2), (observation, 1)):
                    paths = dodging.laser_paths(frame, (), 0, 1, 0.0)
                    self.assertEqual(
                        dodging.beam_hit(paths, *player, frame=1, margin=0.0), expected == 1,
                    )
                    for boxes, beams in (((dodging.laser_box(frame.enemy_lasers[0]),), ()), ((), paths)):
                        self.assertEqual(dodging.survival(
                            *player, 0.0, 0.0, boxes, beams=beams, horizon=1,
                            margin=0.0, movement=frame.movement,
                        )[0], expected)

                self.assertEqual(snapshot, original)
                self.assertIs(snapshot.enemy_lasers, raw_lasers)
                self.assertEqual(snapshot.enemy_lasers[0], EnemyLaser(*native["enemy_lasers"][0]))
                self.assertEqual(snapshot.enemy_lasers[0].width, 96.0)
                self.assertEqual(observation.pickups, tuple(item.to_pickup() for item in snapshot.resources))
                self.assertIs(observation.enemies, snapshot.enemies)
                self.assertIs(observation.enemy_bullets, snapshot.enemy_bullets)

    def test_power_pickup_ids(self) -> None:
        for raw in range(12):
            with self.subTest(raw=raw):
                self.assertEqual(Resource(0, 0, raw).is_power, raw in (1, 4, 10, 11))


if __name__ == "__main__":
    unittest.main()
