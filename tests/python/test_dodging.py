import math
import unittest
from dataclasses import replace

from auto_th import ContactEnemy, LaserSchedule
from auto_th10 import Action, Point
from auto_th10.types import TH10_MOVEMENT
from fakes import make_bullet, make_enemy, make_laser, make_snapshot
from training import dodging
from training.policy import EvasivePolicy


class BoxesFromTests(unittest.TestCase):
    def test_a_bullet_carries_its_box_and_its_velocity(self) -> None:
        snapshot = make_snapshot(player=(0.0, 400.0), enemy_bullets=(make_bullet(20.0, 400.0, dx=-3.0, dy=0.0),))

        (box,) = dodging.boxes_from(snapshot)

        self.assertEqual(box, dodging.box(20.0, 400.0, 4.0, 4.0, dx=-3.0, dy=0.0))

    def test_disc_rejects_corner_and_tracks_motion(self) -> None:
        bullet = replace(make_bullet(18, 400, size=28, dx=-4, dy=0), circular=True)
        snapshot = make_snapshot(player=(0, 400), enemy_bullets=(bullet,))
        hazards = dodging.boxes_from(snapshot)
        for y, expected in ((400, 1), (402, 1), (403, 2), (414, 4)):
            with self.subTest(y=y):
                hit, _, _ = dodging.survival(
                    0, y, 0, 0, hazards, movement=TH10_MOVEMENT, horizon=3, margin=2,
                )
                self.assertEqual(hit, expected)

    def test_crowding_prioritizes_incoming_shots_and_body_radius(self) -> None:
        bullets = (make_bullet(10, 400, dx=1, dy=0),) * 24 + (make_bullet(30, 400, dx=-5, dy=0),)
        enemies = (ContactEnemy(50, 400, 24, 24, 49), ContactEnemy(0, 400, 40, 40, None))
        snapshot = make_snapshot(player=(0, 400), enemies=enemies, enemy_bullets=bullets)
        shot, body = dodging.boxes_from(snapshot, limit=2)
        self.assertEqual(shot[0], 30)
        self.assertEqual(body, dodging.box(50, 400, 49, 49, circular=True))
        self.assertEqual(dodging.threat_value(0, 400, enemies[1:]), 0)

    def test_moving_body_closes_on_player_before_centre_enters_scan(self) -> None:
        enemy = ContactEnemy(160, 400, 24, 24, 130)
        snapshot = make_snapshot(player=(0, 400), enemies=(enemy,))
        previous = (replace(enemy, x=166),)
        bodies = dodging.body_boxes(snapshot, previous, elapsed=2)
        self.assertEqual(bodies, (dodging.box(160, 400, 130, 130, dx=-3, circular=True),))
        self.assertEqual(dodging.survival(0, 400, 0, 0, bodies, movement=TH10_MOVEMENT, horizon=12)[0], 10)
        self.assertFalse(dodging.body_boxes(snapshot, previous, elapsed=2, radius=150))

    def test_growth_affects_priority_hit_time_and_braking(self) -> None:
        enemy = ContactEnemy(35, 400, 24, 24, 10)
        previous = (replace(enemy, contact_radius=2),)
        snapshot = make_snapshot(player=(0, 400), enemies=(enemy,), enemy_bullets=(make_bullet(12, 400),))
        bodies = dodging.body_boxes(snapshot, previous, elapsed=2)
        self.assertEqual(bodies, (dodging.box(35, 400, 10, 10, circular=True, growth=4),))
        self.assertEqual(dodging.boxes_from(snapshot, bodies=bodies, limit=1), bodies)
        self.assertEqual(dodging.survival(0, 400, 0, 0, bodies, movement=TH10_MOVEMENT, horizon=12)[0], 7)
        self.assertEqual(dodging.survival(
            0, 400, 0, 0, bodies, movement=TH10_MOVEMENT, horizon=8, elapsed=4,
        )[0], 3)
        self.assertEqual(dodging.survival(
            -10, 400, 0, 0, bodies, movement=TH10_MOVEMENT, horizon=12,
        )[0], 13)

    def test_moving_expanding_circle_keeps_growth_clock_after_braking(self) -> None:
        body = ContactEnemy(40, 400, 24, 24, 10)
        snapshot = make_snapshot(player=(0, 400), enemies=(body,))
        previous = (replace(body, x=44, contact_radius=6),)
        bodies = dodging.body_boxes(snapshot, previous, elapsed=2)
        # At frame 8 the centre reaches x=24 and the radius reaches 26.
        self.assertEqual(dodging.survival(0, 400, 0, 0, bodies, movement=TH10_MOVEMENT, horizon=12)[0], 8)
        # Braking advances the centre by four frames, not the starting radius.
        later = (dodging.box(32, 400, 10, 10, dx=-2, circular=True, growth=2),)
        self.assertEqual(dodging.survival(
            0, 400, 0, 0, later, movement=TH10_MOVEMENT, horizon=8, elapsed=4,
        )[0], 4)

    def test_body_matching_ignores_order_and_does_not_extrapolate_shrinking(self) -> None:
        a = ContactEnemy(0, 400, 24, 24, 10)
        b = replace(a, x=10)
        snapshot = make_snapshot(player=(0, 400), enemies=(a, b))
        previous = (replace(b, x=12, contact_radius=14), replace(a, x=-2, contact_radius=6))
        left, right = dodging.body_boxes(snapshot, previous, elapsed=2)
        self.assertEqual(left[4:], (1, 0, True, 2))
        self.assertEqual(right[4:], (-1, 0, True, 0))

    def test_uncertain_matches_keep_current_geometry(self) -> None:
        a = ContactEnemy(0, 400, 24, 24, 10)
        b = replace(a, x=2)
        for current, previous, elapsed in (
            ((a,), (b,), 0), ((a,), (b,), 5), ((a,), (replace(b, x=50),), 1),
            ((a,), (b, replace(b, x=-3)), 1),
            ((a,), (b, replace(b, x=-2)), 1), ((a, replace(a, x=4)), (b,), 1),
            ((a,), (replace(b, contact_radius=None),), 1), ((a,), (replace(b, contact_radius=80),), 1),
        ):
            snapshot = make_snapshot(player=(0, 400), enemies=current)
            with self.subTest(current=current, previous=previous, elapsed=elapsed):
                self.assertEqual(dodging.body_boxes(snapshot, previous, elapsed), dodging.body_boxes(snapshot))

    def test_rectangle_uses_observed_translation(self) -> None:
        snapshot = make_snapshot(player=(0, 400), enemies=(make_enemy(30, 400),))
        bodies = dodging.body_boxes(snapshot, (make_enemy(33, 396),), elapsed=1)
        self.assertEqual(bodies, (dodging.box(30, 400, 12, 12, dx=-3, dy=4),))

    def test_long_rectangle_does_not_displace_incoming_bullet(self) -> None:
        wall = replace(make_bullet(0, 360, dy=0), width=100, height=4)
        incoming = make_bullet(50, 400, dx=-5, dy=0)
        snapshot = make_snapshot(player=(0, 400), enemy_bullets=(wall, incoming))
        self.assertEqual(dodging.boxes_from(snapshot, limit=1)[0][0], 50)

    def test_warning_beam_is_visible_but_not_lethal(self) -> None:
        warning = replace(make_laser(0, 400), active=False)
        snapshot = make_snapshot(player=(0, 400), enemy_lasers=(warning,))
        self.assertEqual(dodging.boxes_from(snapshot), ())
        self.assertEqual(dodging.laser_paths(snapshot, (), 0, 12, 4.5), ())

    def test_the_lead_scales_the_velocity(self) -> None:
        snapshot = make_snapshot(player=(0.0, 400.0), enemy_bullets=(make_bullet(20.0, 400.0, dx=-4.0, dy=0.0),))

        (box,) = dodging.boxes_from(snapshot, lead=0.5)

        self.assertEqual(box[4], -2.0)

    def test_a_bullet_that_cannot_reach_is_dropped(self) -> None:
        snapshot = make_snapshot(player=(0.0, 400.0), enemy_bullets=(make_bullet(0.0, 0.0),))

        self.assertEqual(dodging.boxes_from(snapshot), ())

    def test_only_the_nearest_hazards_are_kept(self) -> None:
        bullets = tuple(make_bullet(float(x), 400.0) for x in (-10, -5, 0, 5, 10))
        snapshot = make_snapshot(player=(0.0, 400.0), enemy_bullets=bullets)

        boxes = dodging.boxes_from(snapshot, limit=3)

        self.assertEqual([box[0] for box in boxes], [0.0, -5.0, 5.0])

    def test_an_enemy_is_a_hazard_of_its_own_size(self) -> None:
        snapshot = make_snapshot(player=(0.0, 400.0), enemies=(make_enemy(10.0, 400.0, size=48.0),))

        (box,) = dodging.boxes_from(snapshot)

        self.assertEqual(box, dodging.box(10.0, 400.0, 24.0, 24.0))

    def test_a_laser_is_boxed_however_far_away_it_is(self) -> None:
        # A laser box is long and thin, so its centre says nothing about whether
        # it covers the player: it must not be dropped by distance.
        snapshot = make_snapshot(player=(0.0, 400.0), enemy_lasers=(make_laser(0.0, 0.0),))

        boxes = dodging.boxes_from(snapshot)

        self.assertEqual(len(boxes), 1)

    def test_a_laser_survives_the_limit_that_thins_the_bullets(self) -> None:
        snapshot = make_snapshot(
            player=(0.0, 400.0),
            enemy_bullets=(make_bullet(6.0, 400.0, dx=0.0, dy=0.0),),
            enemy_lasers=(make_laser(0.0, 0.0),),
        )

        boxes = dodging.boxes_from(snapshot, limit=1)

        self.assertEqual(len(boxes), 2)


class RectanglePriorityTests(unittest.TestCase):
    def test_elongated_incoming_rectangle_ranks_before_static_decoys(self) -> None:
        bullet = replace(make_bullet(20, 300, dx=-10, dy=10), width=8, height=200)
        decoys = tuple(make_bullet(-10 - i * 0.001, 390, size=8, dx=0, dy=0) for i in range(24))
        view = make_snapshot(player=(0, 390), enemy_bullets=decoys + (bullet,)).to_observation()
        hazard = dodging.box(20, 300, 4, 100, dx=-10, dy=10)

        self.assertEqual(dodging._priority(hazard, 0, 390, 12, Point(0, 0), ()), (-4, 2))
        self.assertEqual(dodging.survival(
            0, 390, 0, 0, (hazard,), movement=view.movement, horizon=12, margin=0,
        )[0], 2)
        selected = dodging.boxes_from(view)
        self.assertEqual(len(selected), 24)
        self.assertEqual(selected[0], hazard)
        self.assertEqual([b[0] for b in selected[1:]], [b.x for b in decoys[:23]])

    def test_rectangle_minimum_matches_frame_scan_across_axes_and_drift(self) -> None:
        # Include elongated shapes on either axis, receding and stationary
        # hazards, plateaus, horizon endpoints, and nonzero player drift.
        for w, h in ((4, 100), (100, 4), (4, 4)):
            for rx, ry in ((20, -90), (-90, 20), (0, 0), (70, -60)):
                for dx, dy in ((-10, 10), (10, -10), (0, 10), (10, 0), (0, 0), (0.3, -1.7)):
                    for drift in (Point(0, 0), Point(2, -1)):
                        for horizon in (0, 1, 2, 7, 12, 60):
                            hazard = dodging.box(rx, 390 + ry, w, h, dx=dx, dy=dy)
                            expected = min(
                                (max(abs(rx + (dx - drift.x) * t) - w,
                                     abs(ry + (dy - drift.y) * t) - h), t)
                                for t in range(horizon + 1)
                            )
                            with self.subTest(hazard=hazard, drift=drift, horizon=horizon):
                                self.assertEqual(
                                    dodging._priority(hazard, 0, 390, horizon, drift, ()), expected,
                                )

    def test_clipped_rectangle_path_matches_survival_wall_slide(self) -> None:
        x, y = 182, 430
        drift = Point(3, 2)
        clipped = tuple((min(184, x + drift.x * t), min(432, y + drift.y * t)) for t in range(13))
        for w, h, dx, dy in ((4, 100, -10, 10), (100, 4, 10, -10), (4, 100, 10, 0)):
            hazard = dodging.box(204, 340, w, h, dx=dx, dy=dy)
            expected = min(
                (max(abs(204 + dx * t - px) - w, abs(340 + dy * t - py) - h), t)
                for t, (px, py) in enumerate(clipped)
            )
            self.assertEqual(dodging._priority(hazard, x, y, 12, drift, clipped), expected)

    def test_circle_priority_retains_continuous_approach_and_growth(self) -> None:
        hazard = dodging.box(20, 300, 4, 4, dx=-10, dy=10, circular=True)
        clearance, t = dodging._priority(hazard, 0, 390, 12, Point(0, 0), ())
        self.assertEqual(t, 5.5)
        self.assertAlmostEqual(clearance, math.hypot(-35, -35) - 4)
        growing = dodging.box(20, 300, 4, 4, dx=-10, dy=10, circular=True, growth=2)
        expected = min((math.hypot(20 - 10 * t, -90 + 10 * t) - 4 - 2 * min(t, 8), t)
                       for t in range(13))
        self.assertEqual(dodging._priority(growing, 0, 390, 12, Point(0, 0), ()), expected)
        drift = Point(2, -1)
        clearance, t = dodging._priority(hazard, 0, 390, 12, drift, ())
        expected_t = -(20 * -12 - 90 * 11) / (12 ** 2 + 11 ** 2)
        self.assertAlmostEqual(t, expected_t)
        self.assertAlmostEqual(clearance, math.hypot(20 - 12 * t, -90 + 11 * t) - 4)
        clipped = tuple((min(184, 182 + 3 * t), min(432, 430 + 2 * t)) for t in range(13))
        expected = min((math.hypot(20 - 10 * t - px, 300 + 10 * t - py) - 4 - 2 * min(t, 8), t)
                       for t, (px, py) in enumerate(clipped))
        self.assertEqual(dodging._priority(growing, 182, 430, 12, Point(3, 2), clipped), expected)

    def test_capped_policy_first_action_and_closed_loop_survive_all_hazards(self) -> None:
        bullet = replace(make_bullet(20, 300, dx=-10, dy=10), width=8, height=200)
        decoys = tuple(make_bullet(-10 - i * 0.001, 390, size=8, dx=0, dy=0) for i in range(24))
        initial = make_snapshot(player=(0, 390), enemy_bullets=decoys + (bullet,)).to_observation()
        move_mask = Action.LEFT | Action.RIGHT | Action.UP | Action.DOWN | Action.FOCUS
        moves = {key: (dx, dy) for key, dx, dy in dodging.moves(movement=initial.movement)}
        for cap in (dodging.MAX_HAZARDS, None):
            with self.subTest(cap=cap):
                policy = EvasivePolicy(max_hazards=cap)
                view = initial
                for frame in range(12):
                    action = policy.decide(view)
                    self.assertFalse(action & Action.BOMB)
                    vx, vy = moves[action & move_mask]
                    # Never use the capped set as the collision oracle.
                    hazards = tuple(dodging.box(b.x, b.y, b.width / 2, b.height / 2, dx=b.dx, dy=b.dy)
                                    for b in view.enemy_bullets)
                    if frame == 0:
                        self.assertEqual(dodging.survival(
                            view.player.x, view.player.y, vx, vy, hazards,
                            movement=view.movement, horizon=12, margin=0,
                        )[0], 13)
                    hit, px, py = dodging.survival(
                        view.player.x, view.player.y, vx, vy, hazards,
                        movement=view.movement, horizon=1, margin=0,
                    )
                    self.assertEqual(hit, 2, (frame, action))
                    view = replace(view, player=Point(px, py), enemy_bullets=tuple(
                        replace(b, x=b.x + b.dx, y=b.y + b.dy) for b in view.enemy_bullets
                    ))


class LaserPathTests(unittest.TestCase):
    def test_future_activation_widening_and_expiry_include_elapsed(self) -> None:
        plan = LaserSchedule(5, 3, 9, 4, 16, 8, 40)
        warning = replace(make_laser(0, 400, size=2), active=False, schedule=plan)
        snapshot = make_snapshot(player=(20, 400), enemy_lasers=(warning,))
        self.assertFalse(dodging.laser_paths(snapshot, (), 0, 2, 0))
        beams = dodging.laser_paths(snapshot, (), 0, 10, 0)
        for y, elapsed, expected in ((400, 0, 3), (403, 2, 4), (404, 7, 1), (400, 8, 3)):
            hit, _, _ = dodging.survival(
                20, y, 0, 0, (), horizon=10 - elapsed, margin=0, beams=beams,
                elapsed=elapsed, movement=TH10_MOVEMENT,
            )
            self.assertEqual(hit, expected)
        self.assertFalse(dodging.beam_hit(beams, 41, 400, 7, 0))

    def test_rotation_crosses_angle_wrap_and_rejects_recycled_track(self) -> None:
        plan = LaserSchedule(7, -2, 20, 0, 4, 0, 180)
        laser = replace(make_laser(0, 300, size=4, radian=-math.pi), height=180, schedule=plan)
        prior = replace(laser, radian=math.pi - 0.2, schedule=replace(plan, start=0, end=22))
        y = 300 - 160 * math.sin(0.1)
        snapshot = make_snapshot(player=(-160 * math.cos(0.1), y), enemy_lasers=(laser,))
        beams = dodging.laser_paths(snapshot, (prior,), 2, 1, 0)
        self.assertTrue(dodging.beam_hit(beams, snapshot.player.x, y, 1, 0))
        stale = replace(prior, schedule=plan)
        self.assertFalse(dodging.laser_paths(snapshot, (stale,), 2, 1, 0))

    def test_scheduled_origin_can_move_sideways(self) -> None:
        plan = LaserSchedule(7, -1, 10, 0, 4, 0, 50)
        laser = replace(make_laser(0, 300, size=4), height=50, schedule=plan)
        prior = replace(laser, y=298, schedule=replace(plan, start=0, end=11))
        snapshot = make_snapshot(player=(20, 306), enemy_lasers=(laser,))
        beams = dodging.laser_paths(snapshot, (prior,), 1, 3, 0)
        self.assertTrue(dodging.beam_hit(beams, 20, 306, 3, 0))
        self.assertFalse(dodging.beam_hit(beams, 20, 306, 2, 0))

    def test_diagonal_beam_does_not_fill_its_envelope(self) -> None:
        laser = make_laser(0.0, 300.0, size=80.0, radian=math.pi / 4)
        snapshot = make_snapshot(player=(50.0, 300.0), enemy_lasers=(laser,))
        beams = dodging.laser_paths(snapshot, (), 0, 12, 4.5)
        self.assertEqual(len(beams), 1)
        for y, expected in ((300.0, 2), (350.0, 1)):
            hit, _, _ = dodging.survival(
                50.0, y, 0.0, 0.0, (), movement=TH10_MOVEMENT, horizon=1, beams=beams,
            )
            self.assertEqual(hit, expected)

    def test_translation_uses_elapsed_frames_including_braking_prefix(self) -> None:
        before = make_laser(-12.0, 400.0)
        laser = make_laser(0.0, 400.0)
        snapshot = make_snapshot(player=(30.0, 400.0), enemy_lasers=(laser,))
        beams = dodging.laser_paths(snapshot, (before,), 2, 12, 4.5)
        for elapsed in (0, 2):
            hit, _, _ = dodging.survival(
                30.0, 400.0, 0.0, 0.0, (), movement=TH10_MOVEMENT, horizon=8, beams=beams, elapsed=elapsed,
            )
            self.assertEqual(hit + elapsed, 3)

    def test_warning_does_not_break_tracking_of_active_parallel_beam(self) -> None:
        warning = replace(make_laser(0, 400), active=False)
        snapshot = make_snapshot(player=(30, 400), enemy_lasers=(make_laser(0, 400), warning))
        history = (make_laser(-6, 400), warning)
        (beam,) = dodging.laser_paths(snapshot, history, 1, 12, 4.5)
        self.assertEqual(beam[-1], 6)

    def test_parallel_beams_do_not_hide_a_unique_moving_beam(self) -> None:
        pair = (make_laser(0.0, 400.0, radian=1.0),) * 2
        snapshot = make_snapshot(
            player=(30.0, 400.0), enemy_lasers=pair + (make_laser(0.0, 400.0),),
        )
        history = pair + (make_laser(-6.0, 400.0),)
        beams = dodging.laser_paths(snapshot, history, 1, 12, 4.5)
        self.assertEqual([beam[-1] for beam in beams], [0.0, 0.0, 6.0])

    def test_ambiguous_or_sideways_motion_is_not_extrapolated(self) -> None:
        laser = make_laser(0.0, 400.0)
        snapshot = make_snapshot(player=(30.0, 400.0), enemy_lasers=(laser,))
        previous = make_laser(-6.0, 400.0)
        for history in ((previous, previous), (make_laser(-6.0, 401.0),), ()):
            beams = dodging.laser_paths(snapshot, history, 1, 12, 4.5)
            self.assertEqual(beams[0][-1], 0.0)


class LaserBoxTests(unittest.TestCase):
    def test_a_straight_laser_is_boxed_around_its_rotated_rectangle(self) -> None:
        laser = make_laser(0.0, 0.0, size=8.0, radian=0.0)

        box = dodging.laser_box(laser)

        # A quarter of the width either side of the origin and the height
        # downwards makes a 4 px wide, 8 px tall rectangle; the quarter turn
        # stands it up, so the box around it is 8 px wide and 4 px tall.
        self.assertAlmostEqual(box[0], 4.0)
        self.assertAlmostEqual(box[1], 0.0)
        self.assertAlmostEqual(box[2], 4.0)
        self.assertAlmostEqual(box[3], 2.0)

    def test_a_laser_at_a_right_angle_is_left_alone(self) -> None:
        # The arc offset cancels a quarter turn, so this one is not turned at
        # all: 4 px wide and 8 px tall stays that way.
        laser = make_laser(0.0, 0.0, size=8.0, radian=math.pi / 2.0)

        box = dodging.laser_box(laser)

        self.assertAlmostEqual(box[0], 0.0)
        self.assertAlmostEqual(box[1], 4.0)
        self.assertAlmostEqual(box[2], 2.0)
        self.assertAlmostEqual(box[3], 4.0)


class SurvivalTests(unittest.TestCase):
    def test_a_clear_move_survives_the_whole_horizon(self) -> None:
        frames, end_x, end_y = dodging.survival(
            0.0, 400.0, 2.0, 0.0, (), movement=TH10_MOVEMENT, horizon=5,
        )

        self.assertEqual(frames, 6)
        self.assertEqual((end_x, end_y), (10.0, 400.0))

    def test_a_hazard_on_the_player_hits_on_the_first_frame(self) -> None:
        bullet = dodging.box(0.0, 400.0, 4.0, 4.0)

        frames, _, _ = dodging.survival(0.0, 400.0, 0.0, 0.0, (bullet,), movement=TH10_MOVEMENT, horizon=5)

        self.assertEqual(frames, 1)

    def test_a_bullet_is_extrapolated_by_its_velocity(self) -> None:
        bullet = dodging.box(0.0, 200.0, 4.0, 4.0, dy=10.0)

        frames, _, _ = dodging.survival(
            0.0, 400.0, 0.0, 0.0, (bullet,), movement=TH10_MOVEMENT, horizon=25,
        )

        self.assertEqual(frames, 20)

    def test_a_move_into_the_wall_slides_along_it(self) -> None:
        frames, end_x, end_y = dodging.survival(
            184.0, 400.0, 3.0, -3.0, (), movement=TH10_MOVEMENT, horizon=3,
        )

        self.assertEqual(frames, 4)
        self.assertEqual((end_x, end_y), (184.0, 391.0))

    def test_bottom_wall_prevents_running_away_from_a_falling_bullet(self) -> None:
        bullet = dodging.box(0.0, 410.0, 2.0, 2.0, dy=4.0)
        result = dodging.survival(0.0, 432.0, 0.0, 4.5, (bullet,), movement=TH10_MOVEMENT, horizon=6)
        self.assertEqual(result, (4, 0.0, 432.0))

    def test_player_stops_at_the_top_left_corner(self) -> None:
        result = dodging.survival(-182.0, 34.0, -3.0, -3.0, (), movement=TH10_MOVEMENT, horizon=2)
        self.assertEqual(result, (3, -184.0, 32.0))

    def test_the_margin_is_what_turns_a_near_miss_into_a_hit(self) -> None:
        bullet = dodging.box(4.0, 400.0, 1.0, 1.0)

        hit, _, _ = dodging.survival(0.0, 400.0, 0.0, 0.0, (bullet,), movement=TH10_MOVEMENT, horizon=1)
        miss, _, _ = dodging.survival(
            0.0, 400.0, 0.0, 0.0, (bullet,), movement=TH10_MOVEMENT, horizon=1, margin=0.0,
        )

        self.assertEqual(hit, 1)
        self.assertEqual(miss, 2)


class ValueTests(unittest.TestCase):
    def test_the_bottom_middle_is_the_best_spot_on_an_empty_field(self) -> None:
        best = dodging.position_value(0.0, 390.0)

        self.assertGreater(best, dodging.position_value(0.0, 400.0))
        self.assertGreater(best, dodging.position_value(0.0, 100.0))
        self.assertGreater(best, dodging.position_value(150.0, 390.0))
        self.assertGreater(dodging.position_value(0.0, 150.0), dodging.position_value(0.0, 20.0))

    def test_the_field_does_not_run_out_of_room(self) -> None:
        self.assertGreaterEqual(dodging.position_value(200.0, 480.0), 0.0)

    def test_the_very_bottom_edge_is_not_the_best_spot(self) -> None:
        self.assertGreater(dodging.position_value(0.0, 390.0), dodging.position_value(0.0, 480.0))

    def test_aiming_scores_the_enemy_the_player_is_under(self) -> None:
        enemy = make_enemy(0.0, 100.0)

        lanes = dodging.aim_lanes(make_snapshot(player=(0, 400), enemies=(enemy,)).to_observation(), 12)
        self.assertGreater(dodging.aim_value(0, 400, lanes), dodging.aim_value(100, 400, lanes))
        self.assertEqual(dodging.aim_value(0, 400, ()), 0.0)

    def test_aim_requires_a_forward_shot_at_both_ends_of_the_walk(self) -> None:
        enemy = ContactEnemy(0, 380, 30, 20, contact_radius=None)
        view = replace(make_snapshot(player=(0, 400)).to_observation(), enemies=(enemy,))
        lanes = dodging.aim_lanes(view, 12)
        self.assertGreater(dodging.aim_value(0, 375, lanes), 0)
        self.assertEqual(dodging.aim_value(0, 365, lanes), 0)
        passed = replace(view, player=Point(0, 365))
        self.assertEqual(dodging.aim_lanes(passed, 12), ())

    def test_a_resource_point_pulls_harder_the_closer_it_is(self) -> None:
        point = Point(0.0, 300.0)

        self.assertGreater(
            dodging.resource_value(0.0, 300.0, (point,)),
            dodging.resource_value(0.0, 400.0, (point,)),
        )
        self.assertEqual(dodging.resource_value(0.0, 400.0, ()), 0.0)

    def test_standing_under_an_enemy_that_is_still_firing_costs_the_most(self) -> None:
        enemy = make_enemy(0.0, 100.0)

        under = dodging.threat_value(0.0, 50.0, (enemy,))
        beside = dodging.threat_value(100.0, 150.0, (enemy,))
        below = dodging.threat_value(0.0, 350.0, (enemy,))

        self.assertLess(under, beside)
        self.assertLess(under, below)

    def test_an_enemy_past_the_firing_line_only_counts_as_a_body(self) -> None:
        enemy = make_enemy(0.0, 300.0)

        value = dodging.threat_value(0.0, 400.0, (enemy,))

        # 100 px away: inside the close range, and not under it.
        self.assertAlmostEqual(value, -(1.0 - 100.0 / math.sqrt(dodging.THREAT_RANGE_SQR)) ** 2)
        farther = make_enemy(80, 300)
        self.assertEqual(value, dodging.threat_value(0, 400, (farther, enemy)))


class AttackValueTests(unittest.TestCase):
    def test_a_bullet_flying_at_the_spot_is_the_worst_case(self) -> None:
        # 40 px up and closing: inside the band.
        boxes = (dodging.box(0.0, 360.0, 3.0, 3.0, dy=2.0),)

        self.assertAlmostEqual(dodging.attack_value(0.0, 400.0, boxes), -2.0)

    def test_a_bullet_flying_away_does_not_count(self) -> None:
        boxes = (dodging.box(0.0, 360.0, 3.0, 3.0, dy=-2.0),)

        self.assertAlmostEqual(dodging.attack_value(0.0, 400.0, boxes), 0.0)

    def test_the_worst_bullet_decides_rather_than_the_average(self) -> None:
        # One coming for the player and two flying away: the mean would be
        # -0.67, which is the dilution that buries this term in a heavy stage.
        boxes = (
            dodging.box(0.0, 360.0, 3.0, 3.0, dy=2.0),
            dodging.box(0.0, 360.0, 3.0, 3.0, dy=-2.0),
            dodging.box(0.0, 360.0, 3.0, 3.0, dy=-2.0),
        )

        self.assertAlmostEqual(dodging.attack_value(0.0, 400.0, boxes), -2.0)

    def test_a_bullet_that_is_not_moving_has_no_course_to_avoid(self) -> None:
        boxes = (dodging.box(0.0, 360.0, 3.0, 3.0),)

        self.assertEqual(dodging.attack_value(0.0, 400.0, boxes), 0.0)

    def test_a_bullet_outside_the_band_is_ignored(self) -> None:
        boxes = (dodging.box(0.0, 300.0, 3.0, 3.0, dy=2.0),)

        self.assertEqual(dodging.attack_value(0.0, 400.0, boxes), 0.0)


class MovesTests(unittest.TestCase):
    def test_offers_both_speeds_and_standing_still(self) -> None:
        offered = dodging.moves(movement=TH10_MOVEMENT)

        self.assertEqual(len(offered), 17)
        self.assertIn((Action.FOCUS, 0.0, 0.0), offered)

    def test_without_focus_only_the_full_speed_is_offered(self) -> None:
        offered = dodging.moves(movement=TH10_MOVEMENT, focus=False)

        self.assertEqual(len(offered), 9)
        self.assertTrue(all(not (action & Action.FOCUS) for action, _, _ in offered))

    def test_a_diagonal_covers_the_same_distance_as_a_straight_step(self) -> None:
        for action, step_x, step_y in dodging.moves(movement=TH10_MOVEMENT):
            if action & (Action.LEFT | Action.RIGHT) and action & (Action.UP | Action.DOWN):
                with self.subTest(action=action):
                    expected = TH10_MOVEMENT.focus_speed if action & Action.FOCUS else TH10_MOVEMENT.normal_speed
                    self.assertAlmostEqual(math.hypot(step_x, step_y), expected)


if __name__ == "__main__":
    unittest.main()
