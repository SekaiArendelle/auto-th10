import unittest
from dataclasses import replace
from itertools import product

from auto_th import Action, EnemyLaser, Inventory, Movement, Observation, Point
from training import dodging
from training.turns import edge_choice, turn_survivors


FIELD = Observation(
    player=Point(0.0, 100.0), inventory=Inventory(1, 0, 0, 0), score=0,
    enemies=(), enemy_bullets=(), enemy_lasers=(), pickups=(),
    movement=Movement(normal_speed=2.0, focus_speed=1.0, x_limit=32.0, top=0.0, bottom=120.0),
)
Move = tuple[Action, float, float]
HORIZONTAL = ((Action.RIGHT, 2.0, 0.0), (Action.LEFT, -2.0, 0.0))


def block(x: float, frame: int) -> dodging.Box:
    """Cross the player's row on exactly one frame."""
    return dodging.box(x, 100.0 - 20 * frame, 0.5, 0.5, dy=20.0)


def search(
    boxes: tuple[dodging.Box, ...], horizon: int, *, snapshot: Observation = FIELD,
    moves: tuple[Move, ...] = HORIZONTAL, beams: tuple[dodging.Beam, ...] = (), margin: float = 0.0,
) -> tuple[Action, ...]:
    ranked = []
    for key, vx, vy in moves:
        hit, _, _ = dodging.survival(
            snapshot.player.x, snapshot.player.y, vx, vy, boxes, beams=beams,
            movement=snapshot.movement, horizon=horizon, margin=margin,
        )
        ranked.append((hit, 0.0, bool(key & Action.FOCUS), key))
    return turn_survivors(snapshot, boxes, beams, moves, ranked, horizon, margin)


class EdgeTests(unittest.TestCase):
    def test_wall_cost_tapers_and_counts_both_axes_at_corner(self) -> None:
        m = Movement(normal_speed=4, focus_speed=2, x_limit=150, top=20, bottom=400)
        self.assertEqual(dodging.wall_cost(-150, 20, m), 2.0)
        self.assertEqual(dodging.wall_cost(120, 370, m), 0.5)
        self.assertEqual(dodging.wall_cost(90, 340, m), 0.0)

    def test_probe_beyond_first_walk_only_demotes_a_trap_with_an_exit_elsewhere(self) -> None:
        candidates = ((5, 2.0, False, Action.RIGHT), (5, 1.0, False, Action.LEFT))

        def choose(*boxes: dodging.Box) -> Action:
            return edge_choice(FIELD, candidates, HORIZONTAL, boxes, (), 0, 4, 0, Point(0, 0))

        # The first four steps are safe either way. Close all three exits
        # from the preferred endpoint on the very next frame.
        trap = tuple(block(x, 5) for x in (6, 8, 10))
        self.assertEqual(choose(*trap), Action.LEFT)
        self.assertEqual(choose(*trap[1:]), Action.RIGHT)
        self.assertEqual(choose(*trap, *(block(-x, 5) for x in (6, 8, 10))), Action.RIGHT)


    def test_clipped_moves_do_not_consume_three_probes_at_one_endpoint(self) -> None:
        field = replace(FIELD, player=Point(32, 100))
        moves = (*HORIZONTAL, (Action.FOCUS, 0, 0), (Action.RIGHT | Action.FOCUS, 1, 0))
        candidates = tuple((5, float(vx), False, key) for key, vx, _ in moves)
        choice = edge_choice(
            field, candidates, moves, (block(32, 5), block(30, 5)), (), 0, 4, 0, Point(0, 0),
        )
        self.assertEqual(choice, Action.LEFT)

    def test_moving_beam_outside_initial_scan_can_close_an_exit(self) -> None:
        laser = EnemyLaser(x=32, y=100, width=4, height=20, radian=0)
        previous = (replace(laser, x=36),)
        field = replace(FIELD, enemy_lasers=(laser,))
        self.assertEqual(dodging.laser_paths(field, previous, 1, 4, 0), ())
        candidates = ((5, 2.0, False, Action.RIGHT), (5, 1.0, False, Action.LEFT))
        choice = edge_choice(field, candidates, HORIZONTAL, (), previous, 1, 4, 0, Point(0, 0))
        self.assertEqual(choice, Action.LEFT)


class TurnTests(unittest.TestCase):
    def test_multiple_turns_keep_both_first_keys_once_in_move_order(self) -> None:
        # The corridor forces a return to centre every second frame.
        walls = (dodging.box(-4, 100, 1, 1), dodging.box(4, 100, 1, 1))
        self.assertEqual(search(walls, 12), (Action.RIGHT, Action.LEFT))

    def test_turn_before_last_safe_frame_into_initially_fatal_direction(self) -> None:
        # Left dies immediately, right-right has no third step. Only RLL works.
        boxes = (block(-2, 1), block(6, 3), block(2, 3))
        self.assertEqual(search(boxes, 3), (Action.RIGHT,))
        self.assertEqual(search(boxes + (block(-2, 3),), 3), ())
        self.assertEqual(search(boxes + (block(2, 1),), 3), ())

    def test_clipped_prefix_and_drift_on_the_return_step(self) -> None:
        snapshot = replace(FIELD, player=Point(31.0, 100.0))
        moves = ((Action.RIGHT, 3.0, 0.0), (Action.LEFT, -1.0, 0.0))
        boxes = (block(30, 1), block(32, 2))
        self.assertEqual(search(boxes, 2, snapshot=snapshot, moves=moves), (Action.RIGHT,))
        # Right clips at 32; left with +1 drift lands at 31, not 30 or 33.
        self.assertEqual(search(boxes + (block(31, 2),), 2, snapshot=snapshot, moves=moves), ())

    def test_growth_uses_absolute_frame_and_stops_at_cap(self) -> None:
        walls = (dodging.box(-4, 100, 1, 1), dodging.box(4, 100, 1, 1))
        for distance, expected in ((8, ()), (9, (Action.RIGHT, Action.LEFT))):
            body = dodging.box(distance - 10, -100, 0, 0, dx=1, dy=20, circular=True, growth=1)
            with self.subTest(distance=distance):
                self.assertEqual(search(walls + (body,), 10), expected)

    def test_circle_uses_squared_margin_not_rectangular_padding(self) -> None:
        # The padded gates at ±5 block both straight walks but not the centre.
        gates = tuple(dodging.box(x, 60, 0, 0, dy=20) for x in (-5, 5))
        for distance, expected in ((5, ()), (6, (Action.RIGHT, Action.LEFT))):
            disc = dodging.box(distance, 60, 3, 3, dy=20, circular=True)
            with self.subTest(distance=distance):
                self.assertEqual(search(gates + (disc,), 2, margin=4), expected)

    def test_translating_laser_uses_absolute_frame_and_finite_length(self) -> None:
        boxes = (block(-4, 2), block(4, 2))
        beam = (-10.0, 100.0, 1.0, 0.0, 1.0, 0.5, 5.0)
        self.assertEqual(search(boxes, 2, beams=(beam,)), ())
        short = (-12.0, *beam[1:])
        self.assertEqual(search(boxes, 2, beams=(short,)), (Action.RIGHT, Action.LEFT))

    def test_dense_gate_beyond_braking_range(self) -> None:
        snapshot = replace(
            FIELD, player=Point(0.0, 400.0), movement=Movement(4.5, 2.0, 184.0, 32.0, 432.0),
        )
        moves = dodging.moves(movement=snapshot.movement)
        discs = tuple(
            dodging.box(float(x), 400.0 + y, 3.0, 3.0, circular=True)
            for x in range(-36, 37, 12) for y in (-25.0, -15.0, 15.0, 25.0)
            if x or abs(y) > 16
        )[:22]
        # At frame 12 the padded walls leave either no gap or 34.5 < x < 37.5.
        # Moving right for eight frames and stopping reaches x=36.
        for gap in (8.0, 12.0):
            boxes = discs + (
                dodging.box(-30.0, -800.0, 60.0, 80.0, dy=100.0),
                dodging.box(80.0 + gap, -800.0, 50.0, 80.0, dy=100.0),
            )
            result = search(boxes, 12, snapshot=snapshot, moves=moves, margin=4.5)
            if gap == 8.0:
                self.assertEqual(result, ())
            else:
                self.assertIn(Action.RIGHT, result)

    def test_small_search_matches_exhaustive_frame_walks(self) -> None:
        moves = ((Action.FOCUS, 0.0, 0.0), *HORIZONTAL)
        snapshot = replace(FIELD, player=Point(-31.0, 100.0))
        for gap in (-30, -28, -26, -24):
            boxes = tuple(block(x, 4) for x in range(-32, -22) if x != gap)
            expected = set()
            for path in product(moves, repeat=4):
                x, y = snapshot.player.x, snapshot.player.y
                for elapsed, (_, vx, vy) in enumerate(path):
                    later = tuple(
                        (hx + dx * elapsed, hy + dy * elapsed, w, h, dx, dy, circle, growth)
                        for hx, hy, w, h, dx, dy, circle, growth in boxes
                    )
                    hit, x, y = dodging.survival(
                        x, y, vx, vy, later, movement=snapshot.movement,
                        elapsed=elapsed, horizon=1, margin=0,
                    )
                    if hit == 1:
                        break
                else:
                    expected.add(path[0][0])
            with self.subTest(gap=gap):
                self.assertEqual(set(search(boxes, 4, snapshot=snapshot, moves=moves)), expected)
