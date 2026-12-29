"""Synthetic finite-horizon evidence; no game, inputs, or bomb rescues."""

import math
import unittest
from dataclasses import replace

from auto_th import Action, EnemyBullet, Movement, Point
from training import dodging, enclosure


MOVEMENT = Movement(4.5, 2, 184, 32, 432)


def ring(
    *, count: int = 12, radius: float = 60, speed: float = 1,
    translation: tuple[float, float] = (0, 0), size: tuple[float, float] = (8, 8),
    circular: bool = False, phase: float = 0,
) -> tuple[EnemyBullet, ...]:
    return tuple(
        EnemyBullet(radius * math.cos(a := phase + i * math.tau / count),
                   350 + radius * math.sin(a), *size,
                   translation[0] - speed * math.cos(a),
                   translation[1] - speed * math.sin(a), circular=circular)
        for i in range(count)
    )


def shells(bullets: tuple[EnemyBullet, ...], *, horizon: int = 12, margin: float = 4.5) -> tuple[enclosure.Shell, ...]:
    return enclosure.detect_shells(bullets, Point(40, 350), horizon=horizon, margin=margin)


def boxes(bullets: tuple[EnemyBullet, ...]) -> tuple[dodging.Box, ...]:
    return tuple(dodging.box(b.x, b.y, b.width / 2, b.height / 2,
                            dx=b.dx, dy=b.dy, circular=b.circular) for b in bullets)


class DetectionTests(unittest.TestCase):
    def test_recognized_class_and_rigid_repositioning(self) -> None:
        for count in (8, 10, 12, 16, 20):
            for phase in (0, 0.07, math.pi / 12):
                bs = ring(count=count, phase=phase, translation=(0.7, -0.3))
                with self.subTest(count=count, phase=phase):
                    self.assertEqual(len(shells(bs)), 1)
                    shifted = tuple(replace(b, x=b.x - 90, y=b.y - 100) for b in bs)
                    self.assertEqual(len(enclosure.detect_shells(
                        shifted, Point(-50, 250), horizon=12, margin=4.5)), 1)

    def test_abstains_on_outgoing_open_irregular_and_translation(self) -> None:
        bs = ring()
        for rejected in (ring(speed=-1), ring(speed=0, translation=(1, 0)),
                         ring(count=6), bs[:8], bs * 6,
                         tuple(replace(b, dx=b.dx + (0.5 if i % 2 else 0))
                               for i, b in enumerate(bs))):
            self.assertFalse(shells(rejected))
        self.assertFalse(shells(bs, horizon=25))
        self.assertFalse(shells(bs, horizon=0))
        self.assertFalse(shells(bs, margin=-1))

    def test_inside_actual_polygon_not_fitted_circle(self) -> None:
        bs = ring(count=8, phase=math.pi / 8)
        for x in (60, 58, 60 * math.cos(math.pi / 8)):
            self.assertFalse(enclosure.detect_shells(bs, Point(x, 350), horizon=12, margin=0))

    def test_rejects_nonconvex_near_circular_polygon(self) -> None:
        bs = tuple(replace(b, x=(x := b.x * (1 + (0.02 if i % 2 else -0.02))),
                           y=(y := 350 + (b.y-350) * (1 + (0.02 if i % 2 else -0.02))),
                           dx=-x/60, dy=-(y-350)/60)
                   for i, b in enumerate(ring(count=32)))
        self.assertFalse(enclosure.detect_shells(bs, Point(0, 350), horizon=12, margin=4.5))

    def test_every_actual_member_support_not_fit_or_mean(self) -> None:
        for circular in (False, True):
            bs = list(ring(circular=circular))
            bs[3] = replace(bs[3], width=22, height=30)
            for margin in (0, 4.5):
                shell, = shells(tuple(bs), margin=margin)
                expected = max(math.hypot(b.x + b.dx * 12 - shell.x, b.y + b.dy * 12 - shell.y)
                               + (math.sqrt((b.width / 2) ** 2 + margin ** 2) if circular
                                  else math.hypot(b.width / 2 + margin, b.height / 2 + margin))
                               for b in bs)
                self.assertAlmostEqual(math.sqrt(shell.outer_squared), expected)

    def test_no_prediction_through_collapse_or_support_closure(self) -> None:
        self.assertFalse(shells(ring(speed=6)))
        self.assertFalse(shells(ring(speed=4.5)))
        self.assertTrue(shells(ring(speed=1)))
        bs = list(ring(radius=16, speed=(16 - 0.05) / 12, size=(0, 0)))
        bs[0] = replace(bs[0], dx=bs[0].dx - 0.06)
        self.assertFalse(enclosure.detect_shells(tuple(bs), Point(0, 350), horizon=12, margin=0))

    def test_separate_groups_and_decoys(self) -> None:
        bs = ring()
        other = tuple(replace(b, x=b.x - 100, y=b.y - 150) for b in ring())
        self.assertEqual(len(shells(bs + other)), 1)
        self.assertEqual(len(shells(bs + (EnemyBullet(100, 100, 8, 8, 0, 0),))), 1)


class CertificateTests(unittest.TestCase):
    def search(self, bs: tuple[EnemyBullet, ...], *, margin: float = 4.5,
               extra: tuple[dodging.Box, ...] = (),
               beams: tuple[dodging.Beam, ...] = ()) -> tuple[enclosure.Certificate, ...]:
        return enclosure.certified_routes(
            Point(40, 350), MOVEMENT, dodging.moves(movement=MOVEMENT),
            boxes(bs) + extra, beams, shells(bs, margin=margin), horizon=12, margin=margin,
        )

    def test_witnesses_survive_full_geometry_and_exit(self) -> None:
        for kw in ({}, {'translation': (1, 0)}, {'size': (12, 12)},
                   {'size': (16, 8)}, {'size': (8, 16)}, {'count': 16}, {'circular': True}):
            for margin in (0, 4.5):
                bs = ring(**kw)
                with self.subTest(kw=kw, margin=margin):
                    routes = self.search(bs, margin=margin)
                    self.assertTrue(routes)
                    for route in routes:
                        self.assertFalse(route.action & Action.BOMB)
                        move = next(m for m in dodging.moves(movement=MOVEMENT) if m[0] == route.action)
                        prefix = route.turn_after or 12
                        hit, x, y = dodging.survival(40, 350, *move[1:], boxes(bs),
                                                   horizon=prefix, margin=margin, movement=MOVEMENT)
                        self.assertGreater(hit, prefix)
                        if route.turn_after is not None:
                            second = next(m for m in dodging.moves(movement=MOVEMENT)
                                          if m[0] == route.second_action)
                            later = tuple((x + dx * prefix, y + dy * prefix, w, h, dx, dy, c, g)
                                          for x, y, w, h, dx, dy, c, g in boxes(bs))
                            hit, x, y = dodging.survival(x, y, *second[1:], later, horizon=12-prefix,
                                                       elapsed=prefix, margin=margin, movement=MOVEMENT)
                            self.assertGreater(hit, 12-prefix)
                        self.assertAlmostEqual(x, route.x)
                        self.assertAlmostEqual(y, route.y)
                        self.assertTrue(all((x-s.x)**2 + (y-s.y)**2 > s.outer_squared
                                            for s in shells(bs, margin=margin)))

    def test_full_extra_hazards_can_invalidate_every_route(self) -> None:
        bs = ring()
        self.assertTrue(self.search(bs))
        self.assertFalse(self.search(bs, extra=(dodging.box(0, 350, 500, 500),)))
        self.assertFalse(self.search(bs, beams=((0, 350, 1, 0, 500, 500, 0),)))

    def test_bounds_and_matching_prediction_parameters(self) -> None:
        bs = ring()
        args = (Point(40, 350), MOVEMENT, dodging.moves(movement=MOVEMENT), boxes(bs), (), shells(bs))
        self.assertFalse(enclosure.certified_routes(*args, horizon=25, margin=4.5))
        self.assertFalse(enclosure.certified_routes(*args, horizon=12, margin=0))
        self.assertFalse(self.search(bs, extra=(dodging.box(-180, 32, 1, 1),) * 65))

    def test_cached_predictions_match_survival_with_growth_and_beam_clock(self) -> None:
        bs = ring(size=(12, 12))
        moves = dodging.moves(movement=MOVEMENT)
        witnessed_turns = 0
        for dx, growth in ((-2, 0), (-1, 0.4), (0, 1), (1.25, 0.4)):
            for bx, by in ((-180, 32), (70, 320), (70, 380)):
                body = dodging.box(bx, by, 2, 2, dx=dx, dy=0.5, circular=True, growth=growth)
                for first in (1, 5, 10):
                    beam = dodging.ScheduledBeam(first, ((0, 300, 1, 0, 25, 2, 1),) * 24)
                    full = boxes(bs) + (body,)
                    routes = self.search(bs, extra=(body,), beams=(beam,))
                    for route in routes:
                        prefix = route.turn_after or 12
                        first_move = next(m for m in moves if m[0] == route.action)
                        hit, x, y = dodging.survival(40, 350, *first_move[1:], full,
                                                   beams=(beam,), horizon=prefix, margin=4.5, movement=MOVEMENT)
                        self.assertGreater(hit, prefix)
                        if route.turn_after is not None:
                            witnessed_turns += 1
                            second = next(m for m in moves if m[0] == route.second_action)
                            later = tuple((x+dx*prefix, y+dy*prefix, w, h, dx, dy, c, g)
                                          for x, y, w, h, dx, dy, c, g in full)
                            hit, x, y = dodging.survival(x, y, *second[1:], later, beams=(beam,),
                                                       elapsed=prefix, horizon=12-prefix, margin=4.5,
                                                       movement=MOVEMENT)
                            self.assertGreater(hit, 12-prefix)
                        self.assertAlmostEqual(x, route.x)
                        self.assertAlmostEqual(y, route.y)
        self.assertGreater(witnessed_turns, 0)

    def test_beam_activation_expiry_and_axial_travel_change_certification(self) -> None:
        bs = ring(size=(12, 12))
        baseline = self.search(bs)
        self.assertTrue(baseline)
        self.assertIsNotNone(baseline[0].turn_after)
        blanket = (-500, 350, 1, 0, 1000, 500, 0)
        # Only the last absolute frame is blocked. Resetting a second leg's
        # clock would incorrectly miss this one-frame schedule.
        self.assertFalse(self.search(bs, beams=(dodging.ScheduledBeam(12, (blanket,)),)))
        self.assertTrue(self.search(bs, beams=(dodging.ScheduledBeam(13, (blanket,)),)))
        self.assertTrue(self.search(bs, beams=(dodging.ScheduledBeam(-1, (blanket, blanket)),)))
        self.assertFalse(self.search(bs, beams=(dodging.ScheduledBeam(1, (blanket,)),)))
        # These finite segments sweep across the entire reachable region at
        # frame 12 only, with opposite signed axial velocities.
        for origin, speed in ((-12500, 1000), (11500, -1000)):
            self.assertFalse(self.search(bs, beams=((origin, 350, 1, 0, 1000, 500, speed),)))

    def test_dense20_is_abstention_not_impossibility(self) -> None:
        self.assertFalse(self.search(ring(count=20)))


if __name__ == '__main__':
    unittest.main()
