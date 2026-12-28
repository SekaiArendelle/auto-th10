import unittest

from auto_th10 import Resource, ResourceKind, Snapshot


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

    def test_power_pickup_ids(self) -> None:
        for raw in range(12):
            with self.subTest(raw=raw):
                self.assertEqual(Resource(0, 0, raw).is_power, raw in (1, 4, 10, 11))


if __name__ == "__main__":
    unittest.main()
