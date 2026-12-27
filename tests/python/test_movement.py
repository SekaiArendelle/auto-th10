import math
import unittest
from types import SimpleNamespace

from auto_th import Action, EnemyLaser, Movement, Pickup, PickupEffect, Point
from auto_th10.types import TH10_MOVEMENT
from training import dodging


MOVEMENT = Movement(normal_speed=6.0, focus_speed=1.0, x_limit=160.0, top=40.0, bottom=400.0)


class MovementTests(unittest.TestCase):
    def test_urgency_rewards_only_bomb_reserve_pickups(self) -> None:
        point = Pickup(0.0, 200.0, PickupEffect.POWER)
        reserve = Pickup(72.0, 200.0, PickupEffect.BOMB_RESERVE)
        self.assertEqual(dodging.resource_value(0.0, 200.0, (point,), urgency=1.0), 1.0)
        self.assertEqual(dodging.resource_value(0.0, 200.0, (point, reserve), urgency=1.0), 1.25)

    def test_shared_helpers_require_explicit_movement(self) -> None:
        with self.assertRaises(TypeError):
            Movement()
        with self.assertRaises(TypeError):
            dodging.moves()
        with self.assertRaises(TypeError):
            dodging.survival(0, 400, 0, 0, (), horizon=1)
        with self.assertRaises(TypeError):
            dodging.ring_forecast(Point(0, 400), (), 2, 0.0)

    def test_explicit_th10_movement_preserves_speed_and_bounds(self) -> None:
        moves = dodging.moves(movement=TH10_MOVEMENT)
        self.assertIn((Action.RIGHT, 4.5, 0.0), moves)
        self.assertIn((Action.UP | Action.FOCUS, 0.0, -2.0), moves)
        end = dodging.survival(183.0, 431.0, 2.0, 2.0, (), horizon=1, movement=TH10_MOVEMENT)
        self.assertEqual(end, (2, 184.0, 432.0))
        end = dodging.survival(0.0, 33.0, 0.0, -2.0, (), horizon=1, movement=TH10_MOVEMENT)
        self.assertEqual(end, (2, 0.0, 32.0))
        boxes = (dodging.box(14.0, 200.0, 1.0, 1.0), dodging.box(15.0, 200.0, 1.0, 1.0))
        forecast = dodging.ring_forecast(Point(0.0, 200.0), boxes, 2, 0.0, movement=TH10_MOVEMENT)
        self.assertEqual(forecast, (dodging.box(14.0, 200.0, 5.0, 5.0),) * 3)

    def test_moves_use_both_speeds(self) -> None:
        moves = dodging.moves(movement=MOVEMENT)
        self.assertIn((Action.RIGHT, 6.0, 0.0), moves)
        self.assertIn((Action.LEFT | Action.FOCUS, -1.0, 0.0), moves)
        self.assertIn((Action.UP, 0.0, -6.0), dodging.moves(focus=False, movement=MOVEMENT))

    def test_survival_clamps_each_frame_before_collision(self) -> None:
        hit = dodging.survival(
            159.0, 399.0, 4.0, 4.0, (dodging.box(160.0, 400.0, 0.0, 0.0),),
            horizon=2, margin=0.0, movement=MOVEMENT,
        )
        self.assertEqual(hit, (1, 160.0, 400.0))
        slide = dodging.survival(-159.0, 46.0, -4.0, -4.0, (), horizon=2, movement=MOVEMENT)
        self.assertEqual(slide, (3, -160.0, 40.0))

    def test_forecast_uses_normal_reach_and_focused_padding(self) -> None:
        boxes = (dodging.box(15.0, 200.0, 1.0, 1.0), dodging.box(16.0, 200.0, 1.0, 1.0))
        forecast = dodging.ring_forecast(Point(0.0, 200.0), boxes, 2, 0.0, movement=MOVEMENT)
        self.assertEqual(forecast, (dodging.box(15.0, 200.0, 3.0, 3.0),) * 3)

    def test_laser_reach_uses_observed_speed(self) -> None:
        laser = EnemyLaser(x=0.0, y=200.0, radian=0.0, width=4.0, height=50.0)
        snapshot = SimpleNamespace(player=Point(10.0, 213.0), enemy_lasers=(laser,), movement=MOVEMENT)
        self.assertEqual(len(dodging.laser_paths(snapshot, (), 0, 2, 0.0)), 1)

    def test_ring_orbit_uses_observed_room_and_focused_travel(self) -> None:
        bullets = tuple(
            SimpleNamespace(x=50.0 * math.cos(a), y=220.0 + 50.0 * math.sin(a), dx=1.0, dy=0.0)
            for a in (i * math.tau / 32 for i in range(32))
        )
        snapshot = SimpleNamespace(
            player=Point(150.0, 220.0), enemies=(Point(0.0, 220.0),), enemy_bullets=bullets,
            enemy_lasers=(), movement=MOVEMENT,
        )
        target = dodging.ring_target(snapshot, 10)
        self.assertIsNotNone(target)
        self.assertAlmostEqual(target.x, 150.0 * math.cos(10.0 / 150.0))
        self.assertAlmostEqual(target.y, 220.0 + 150.0 * math.sin(10.0 / 150.0))
