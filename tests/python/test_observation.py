import unittest
from dataclasses import replace
from unittest.mock import patch

from auto_th import Action, ContactEnemy, Inventory, PickupEffect
from auto_th10 import Resource, ResourceKind, _native
from fakes import make_bullet, make_snapshot
from training.policy import EvasivePolicy


class PolicyObservationTests(unittest.TestCase):
    def test_action_bits_match_native_backend(self) -> None:
        for name, action in Action.__members__.items():
            self.assertEqual(action.value, getattr(_native, name))

    def test_projection_keeps_geometry_and_hides_raw_ids(self) -> None:
        raw = make_snapshot(
            power=39, enemy_bullets=(make_bullet(20, 40),),
            resources=(Resource(10, 20, 999), Resource(30, 40, ResourceKind.CANCEL)),
        )
        view = raw.to_observation()
        self.assertIs(view.enemy_bullets, raw.enemy_bullets)
        self.assertEqual(view.inventory, Inventory(raw.lives, 1.95, 5.0, 1))
        unknown, cancel = view.pickups
        self.assertEqual(unknown.effects, PickupEffect.NONE)
        self.assertFalse(hasattr(unknown, "raw_kind"))
        self.assertEqual(raw.resources[0].raw_kind, 999)
        self.assertEqual(cancel.effects, PickupEffect.SCORE | PickupEffect.SPECIAL)

    def test_power_pickups_replenish_reserves_in_th10(self) -> None:
        for kind in ResourceKind:
            drop = Resource(0, 0, kind)
            self.assertEqual(drop.to_pickup().replenishes_bomb_reserve, drop.is_power)

    def test_faster_player_scans_farther_unless_radius_is_explicit(self) -> None:
        raw = make_snapshot(player=(0, 400), enemy_bullets=(make_bullet(151, 400, dx=-7),))
        view = replace(raw.to_observation(), movement=replace(raw.movement, normal_speed=6))
        for policy, expected in ((EvasivePolicy(), 1), (EvasivePolicy(scan_radius=150), 0)):
            with patch.object(policy, "_escape", wraps=policy._escape) as escape:
                policy.decide(view)
                self.assertEqual(len(escape.call_args.args[1]), expected)

    def test_committed_body_motion_triggers_early_sidestep_at_bottom(self) -> None:
        policy = EvasivePolicy()
        view = make_snapshot(player=(0, 432)).to_observation()
        body = ContactEnemy(0, 332, 24, 24, 88)
        view = replace(view, enemies=(body,), movement=replace(view.movement, bottom=432))
        policy.recommend(replace(view, enemies=(replace(body, y=328),)))
        policy.commit(Action.SHOOT, frames=2)
        policy.elapse(frames=2)
        policy.recommend(replace(view, enemies=()))  # Uncommitted queries do not advance history.
        with patch.object(policy, "_escape", wraps=policy._escape) as escape:
            action = policy.recommend(view)
            self.assertEqual(escape.call_args.args[1][0][5], 1)
            self.assertTrue(action & (Action.LEFT | Action.RIGHT))
            self.assertFalse(action & Action.BOMB)
            policy.reset()
            policy.recommend(view)
            self.assertEqual(escape.call_args.args[1][0][5], 0)

    def test_bombs_depend_on_reserves_and_readiness_not_firepower(self) -> None:
        view = make_snapshot(player=(0, 400), enemy_bullets=(make_bullet(0, 400),)).to_observation()
        for inventory, expected in (
            (Inventory(2, 0, 4, 1), True),
            (Inventory(2, 0, 4, 1, False), False),
            (Inventory(2, 4, 4, 0, True), False),
        ):
            with self.subTest(inventory=inventory):
                action = EvasivePolicy().decide(replace(view, inventory=inventory))
                self.assertEqual(Action.BOMB in action, expected)
