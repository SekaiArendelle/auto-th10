from dataclasses import replace
import math
import pickle
import unittest
from unittest.mock import Mock, call, patch

from auto_th import Action, ContactEnemy, EnemyBullet, EnemyLaser, Observation, PickupEffect, Point, Rect
from training.dodging import _extension_motion, beam_hit, laser_paths
from auto_th11 import Bullet, Th11Env, snapshot
from auto_th11.projection import project


class Th11Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = Mock()
        self.session.status.return_value = (10, 3, 0, 1, 1)
        self.session.snapshot.return_value = (
            3617, 24, 80, 20, 184, 400, 576, 256, (1, 54, 0, 0, 0),
            [(1, 2, 10, 10, 1, 5, 0, 0)], [(3, 4, 4, 4, 1, 2, False, 2)],
            [(1, 2, 1), (4, 5, 99)], [],
        )
        self.enterContext(patch("auto_th11._native.Session", return_value=self.session))
        self.enterContext(patch("auto_th11.env.time.sleep"))

    def test_projection(self) -> None:
        view = snapshot(self.session).to_observation()
        self.assertEqual(view.score, 36170)
        self.assertEqual(view.inventory.power, 1.2)
        self.assertEqual(view.inventory.max_power, 4)
        self.assertEqual(view.inventory.bomb_reserves, 1)
        self.assertEqual(view.movement.focus_speed, 2)
        self.assertEqual(view.enemy_bullets[0].dy, 2)
        self.assertEqual(view.pickups[0].effects, PickupEffect.POWER | PickupEffect.BOMB_RESERVE)
        self.assertEqual(view.pickups[1].effects, PickupEffect.NONE)

    def test_contact_and_bullet_shapes_survive_projection(self) -> None:
        targets, bullets, _, beams = self.session.snapshot.return_value[-4:]
        targets[:] = [
            (0, 30, 40, 40, 1, 8, 0, 0), (1, 2, 24, 24, 0, 0, 0x400002, 7), (3, 4, 24, 24, 2, 0, 0, 0),
        ]
        bullets.append((1, 2, 28, 28, 0, 3, True, 0x12))
        beams.append((0, 0, 2, 360, 1.57, 3))
        frame = snapshot(self.session)
        view = frame.view
        targets.clear()
        self.assertEqual(frame.raw.targets[1].flags, 0x400002)
        self.assertEqual(frame.raw.targets[1].contact_timer, 7)
        self.assertEqual(frame.raw.bullets[1].flags, 0x12)
        self.assertEqual(frame.raw.beams[0].phase, 3)
        self.assertEqual(view.enemies, (
            ContactEnemy(0, 30, 40, 40, 8), ContactEnemy(1, 2, 24, 24, None), Rect(3, 4, 24, 24),
        ))
        self.assertEqual(view.enemy_bullets[1], EnemyBullet(1, 2, 28, 28, 0, 3, circular=True))
        self.assertFalse(view.enemy_lasers[0].active)

    def test_policy_defers_raw_bullets_without_losing_sample(self) -> None:
        rows = self.session.snapshot.return_value[-3]
        rows.append((-2.5, 3.5, 6, 6, -1, 0, True, 0x12))
        expected = tuple(Bullet(*row) for row in rows)
        with patch("auto_th11.session.Bullet", wraps=Bullet) as build:
            frame = snapshot(self.session)
            rows.clear()
            view = frame.to_observation()
            self.assertEqual(view.enemy_bullets, (
                EnemyBullet(3, 4, 4, 4, 1, 2, False), EnemyBullet(-2.5, 3.5, 6, 6, -1, 0, True),
            ))
            build.assert_not_called()
            raw = frame.raw
            self.assertIs(frame.raw, raw)
            self.assertEqual(build.call_count, len(expected))
        self.assertEqual(raw.bullets, expected)
        self.assertEqual(project(raw, 1), view)
        self.session.snapshot.assert_called_once_with()

    def test_pending_raw_survives_frame_copy_and_pickle(self) -> None:
        for copy in (replace, lambda f: pickle.loads(pickle.dumps(f))):
            frame = snapshot(self.session)
            other = copy(frame)
            self.assertEqual(other.raw.bullets, (Bullet(3, 4, 4, 4, 1, 2, False, 2),))
            self.assertEqual(other.raw, frame.raw)
            self.assertIsNone(replace(frame, raw=None).raw)

    def test_bomb_gate_and_rescue_timer(self) -> None:
        raw = self.session.snapshot.return_value
        for defense, frames, ready in (
            ((1, 54, 66, 0, 0), 0, True), ((1, 54, 0, 0, 1), 0, False),
            ((4, 0, 6, 0, 0), 8, True), ((4, 7, 0, 0, 1), 1, True),
            ((4, 7, 0, 1, 0), 1, False), ((4, 8, 0, 0, 0), 0, False),
            ((2, 0, 180, 0, 0), 0, False), ((1, 61, 40, 1, 0), 0, False),
        ):
            with self.subTest(defense=defense):
                self.session.snapshot.return_value = (*raw[:8], defense, *raw[9:])
                inv = snapshot(self.session).view.inventory
                self.assertEqual(inv.deathbomb_frames, frames)
                self.assertEqual(inv.invulnerable_frames, defense[2])
                self.assertIs(inv.can_request_bomb, ready)

    def test_opposing_stage_three_lasers_keep_current_length_and_direction(self) -> None:
        self.assertEqual(snapshot(self.session).view.enemy_lasers, ())
        self.session.snapshot.return_value[-1].extend([
            (-76.9, 114.66, 12, 7.875, math.pi, None), (-76.9, 114.66, 12, 7.875, 0, None),
        ])
        self.assertEqual(snapshot(self.session).to_observation().enemy_lasers, (
            EnemyLaser(x=-76.9, y=114.66, width=12, height=7.875, radian=math.pi),
            EnemyLaser(x=-76.9, y=114.66, width=12, height=7.875, radian=0),
        ))

    def test_moving_growth_enters_route_before_translation(self) -> None:
        beams = self.session.snapshot.return_value[-1]
        beams[:] = [(-40, 400, 12, 8, 0, None, 99, 17, 0, 0, 0, 8, 80, 0, 4, 0)]
        frame = snapshot(self.session)
        view = replace(frame.view, player=Point(0, 400))
        laser, = view.enemy_lasers
        self.assertEqual((laser.schedule.start, laser.schedule.end), (-17, 2**31 - 17))
        self.assertEqual((frame.raw.beams[0].dx, frame.raw.beams[0].growth), (4, 8))
        paths = laser_paths(view, (), 0, 12, 0)
        self.assertFalse(beam_hit(paths, 0, 400, 1, 0))
        self.assertTrue(beam_hit(paths, 0, 400, 4, 0))
        self.assertEqual(_extension_motion(laser, 9), (0, 0))
        self.assertEqual(_extension_motion(laser, 10), (4, 0))

    def test_same_angle_parallel_movers_both_forecast_without_history(self) -> None:
        beams = self.session.snapshot.return_value[-1]
        beams[:] = [
            (-20, y, 12, 8, 0, None, track, 10, 0, 0, 0, 4, 8, 0, 4, 0)
            for y, track in ((395, 99), (405, 100))
        ]
        view = replace(snapshot(self.session).view, player=Point(0, 400))
        paths = laser_paths(view, (), 0, 8, 0)
        self.assertEqual(len(paths), 2)
        for y in (395, 405):
            self.assertFalse(beam_hit(paths, 0, y, 1, 0))
            self.assertTrue(beam_hit(paths, 0, y, 4, 0))

    def test_moving_lifetime_rejects_reuse_and_subtracts_native_extension_motion(self) -> None:
        beams = self.session.snapshot.return_value[-1]

        def view(x: float, length: float, age: int) -> Observation:
            beams[:] = [(x, 400, 12, length, 0, None, 99, age, 0, 0, 0, 4, 16, 0, 4, 0)]
            return replace(snapshot(self.session).view, player=Point(0, 400))

        previous = view(0, 8, 10)
        # Two extension ticks, then one moving tick; an additional 2/tick
        # scripted drift gives observed displacement 4 + 3*2 = 10.
        current = view(10, 16, 13)
        paths = laser_paths(current, previous.enemy_lasers, 3, 2, 0)
        self.assertEqual(paths[0].segments[0][0], 16)
        recycled = view(100, 16, 1)
        paths = laser_paths(recycled, previous.enemy_lasers, 3, 2, 0)
        self.assertEqual(paths[0].segments[0][0], 104)
        # Native scaled time can fail stage-clock continuity conservatively.
        slowed = view(10, 16, 11)
        paths = laser_paths(slowed, previous.enemy_lasers, 3, 2, 0)
        self.assertEqual(paths[0].segments[0][0], 14)

    def test_timed_beam_schedule_uses_post_update_counter(self) -> None:
        beams = self.session.snapshot.return_value[-1]
        for phase, timer, start, end in ((3, 180, 1, 71), (4, 1, 0, 70), (2, 1, -20, 50), (2, 50, -69, 1)):
            beams[:] = [(64, 224, 2, 8, 0, phase, 99, timer, 180, 20, 50, 8, 460, 56)]
            frame = snapshot(self.session)
            laser, = frame.view.enemy_lasers
            plan = laser.schedule
            self.assertEqual((plan.start, plan.end, plan.widening), (start, end, 20))
            self.assertEqual((plan.track, plan.full_width, plan.growth, plan.max_length), (99, 64, 8, 460))
            self.assertEqual(laser.active, phase != 3)
            self.assertEqual(frame.raw.beams[0].target_width, 56)

    def test_zero_widening_still_has_one_transition_frame(self) -> None:
        beams = self.session.snapshot.return_value[-1]
        for phase, timer, start in ((3, 180, 1), (4, 1, 0), (2, 1, -1)):
            beams[:] = [(0, 224, 2, 460, 0, phase, 99, timer, 180, 0, 50, 8, 460, 16)]
            plan = snapshot(self.session).view.enemy_lasers[0].schedule
            self.assertEqual((plan.start, plan.end), (start, start + 51))

    def test_only_wide_timed_beams_change_width(self) -> None:
        self.session.snapshot.return_value[-1].extend([
            (0, 0, 56, 100, 0, None), (0, 0, 32, 100, 0, 2),
            (0, 0, 56, 100, 0, 2), (0, 0, 40, 100, 0, 3),
        ])
        frame = snapshot(self.session)
        self.assertEqual([b.raw_width for b in frame.raw.beams], [56, 32, 56, 40])
        self.assertEqual([(b.width, b.active) for b in frame.view.enemy_lasers], [
            (56, True), (32, True), (64, True), (42.66666793823242, False),
        ])

    def test_pickup_effects_follow_collection_handlers(self) -> None:
        items = self.session.snapshot.return_value[-2]
        items[:] = [(0, 0, kind) for kind in range(1, 12)]
        power = PickupEffect.POWER | PickupEffect.BOMB_RESERVE
        self.assertEqual([item.effects for item in snapshot(self.session).view.pickups], [
            power, PickupEffect.SCORE, PickupEffect.SPECIAL, power, PickupEffect.LIFE, power,
            PickupEffect.LIFE, PickupEffect.SPECIAL | PickupEffect.SCORE, PickupEffect.SPECIAL, power, power,
        ])

    def test_startup_checks_sample_before_attaching(self) -> None:
        for state in [(10, 0, 0, 1, 1), (10, 3, 0, 1, 0), (10, 3, 1, 1, 1)]:
            self.session.status.side_effect = [(10, 3, 0, 1, 1), state, state]
            with self.subTest(state=state), Th11Env() as env, self.assertRaisesRegex(RuntimeError, "startup"):
                env.reset()
        self.session.start.assert_not_called()

    def test_pause_after_last_poll_is_not_a_gameplay_frame(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            paused = (11, 3, 0, 1, 1)
            self.session.status.side_effect = [(10, 0, 0, 1, 1), (11, 0, 0, 1, 1), paused, paused, paused]
            self.session.set_input.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "Unexpected TH11 menu"):
                env.step(Action.SHOOT)
            self.assertNotIn(call(Action.ESCAPE), self.session.set_input.call_args_list)
            self.assertEqual(env.frames, 0)

    def test_clock_regression_after_slow_decision(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.status.side_effect = [(clock, 0, 0, 1, 1) for clock in (20, 15, 15)] + [(15, 3, 0, 1, 1)]
            with self.assertRaisesRegex(RuntimeError, "clock reset: 20 -> 15"):
                env.step(Action.SHOOT)

    def test_partial_copy_without_transition_propagates(self) -> None:
        error = OSError(0, "partial copy", None, 299)
        self.session.snapshot.side_effect = error
        with self.assertRaises(OSError) as caught:
            snapshot(self.session)
        self.assertIs(caught.exception, error)

    def test_partial_copy_during_confirmed_unload_waits_for_new_stage(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (1000, 3, 0, 1, 1)
        with Th11Env() as env:
            env.reset()
            self.session.snapshot.side_effect = [OSError(0, "partial copy", None, 299), self.session.snapshot.return_value]
            self.session.status.side_effect = [
                (1000, 0, 0, 1, 1), (1001, 0, 0, 1, 1), (1001, 0, 0, 1, 1), (0, None, 0, 1, 1),
                (31, 0, 0, 1, 2), (31, 0, 0, 1, 2), (31, 0, 0, 1, 2),
            ]
            transition = env.step(Action.SHOOT)
            self.session.status.side_effect = None
            self.session.status.return_value = (31, 0, 0, 1, 2)
            self.assertEqual(transition.next_observation.stage, 2)
            self.assertEqual(transition.frames, 31)

    def test_inconsistent_frames_fail(self) -> None:
        self.session.status.side_effect = [(n, 0, 0, 1, 1) for n in range(1, 9)]
        with self.assertRaises(RuntimeError):
            snapshot(self.session)

    def test_wrong_pause_entry_never_attaches(self) -> None:
        self.session.status.return_value = (10, 3, 1, 1, 1)
        with Th11Env() as env, self.assertRaises(RuntimeError):
            env.reset()
        self.session.start.assert_not_called()
        self.session.set_input.assert_not_called()

    def apply(self, action: Action) -> None:
        clock, menu, cursor, lives, stage = self.session.status.return_value
        if action == Action.ESCAPE:
            self.session.status.return_value = (clock, 3 - menu, cursor, lives, stage)
        elif action == Action.LEFT:
            self.session.status.return_value = (clock + 3, menu, cursor, lives, stage)
        elif action == Action.RIGHT:
            raise KeyboardInterrupt

    def test_step_counts_actual_clock_and_closes_paused(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.session.set_input.assert_called_with(Action.NONE)
        self.assertEqual(self.session.status.return_value, (13, 3, 0, 1, 1))
        self.session.stop.assert_called_once()
        env.close()
        self.session.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_delayed_decision_waits_for_a_frame_after_press(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.status.return_value = (12, 0, 0, 1, 1)
            with patch("auto_th11.env.time.sleep") as wait:
                transition = env.step(Action.LEFT)
                wait.assert_called_once()
            self.assertEqual(transition.frames, 5)

    def test_native_clear_ends_without_pausing_the_ending(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (10058, 3, 0, 3, 6)
        with Th11Env() as env:
            previous = env.reset()
            self.session.set_input.reset_mock()
            self.session.status.side_effect = [(10058, 0, 0, 3, 6), (10059, None, 0, 3, 6, True)]
            transition = env.step(Action.SHOOT)
            self.assertTrue(transition.terminated)
            self.assertTrue(transition.cleared)
            self.assertIs(transition.next_observation, previous)
            self.assertEqual(transition.frames, 0)
            with self.assertRaisesRegex(RuntimeError, "not running"):
                env.step(Action.LEFT)
        self.session.stop.assert_called_once()
        self.assertNotIn(call(Action.ESCAPE), self.session.set_input.call_args_list)
        self.session.set_input.assert_called_with(Action.NONE)

    def test_stage_clear_releases_keys_and_waits_for_next_stage(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (10058, 3, 0, 3, 1)
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.side_effect = [
                (10058, 0, 0, 3, 1), (0, 0, 0, 3, 1), (0, None, 0, 3, 1), (0, 0, 0, 3, 2),
                (2, 0, 0, 3, 2), (31, 0, 0, 3, 2), (31, 0, 0, 3, 2), (31, 0, 0, 3, 2),
            ]
            transition = env.step(Action.SHOOT)
            self.session.status.side_effect = None
            self.session.status.return_value = (31, 0, 0, 3, 2)
            self.assertEqual(self.session.set_input.call_args_list, [call(Action.SHOOT), call(Action.NONE)])
            self.assertFalse(transition.terminated)
            self.assertEqual(transition.next_observation.stage, 2)
            self.assertEqual(transition.frames, 31)
            self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.assertEqual(env.frames, 34)

    def test_stage_four_deferred_setup_resets_at_thirty(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (12000, 3, 0, 2, 3)
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.snapshot.reset_mock()
            self.session.status.side_effect = [
                (12000, 0, 0, 2, 3),
                *((clock, 0, 0, 2, 4) for clock in (1, 29, 30, 30, 1, 2, 30, 31, 31, 31)),
            ]
            transition = env.step(Action.SHOOT)
            self.session.status.side_effect = None
            self.session.status.return_value = (31, 0, 0, 2, 4)
            self.assertEqual(self.session.set_input.call_args_list, [call(Action.SHOOT), call(Action.NONE)])
            self.session.snapshot.assert_called_once_with()
            self.assertEqual(transition.next_observation.stage, 4)
            self.assertEqual(transition.frames, 31)
            self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.assertEqual(env.frames, 34)

    def test_unload_inside_snapshot_and_late_stage_number(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (1000, 3, 0, 1, 1)
        with Th11Env() as env:
            env.reset()
            self.session.snapshot.side_effect = [ReferenceError(), ReferenceError(), self.session.snapshot.return_value]
            self.session.status.side_effect = [
                (1000, 0, 0, 1, 1), (1001, 0, 0, 1, 1), (1001, 0, 0, 1, 1),
                (1, 0, 0, 1, 1), (31, 0, 0, 1, 2), (31, 0, 0, 1, 2),
                (32, 0, 0, 1, 2), (32, 0, 0, 1, 2), (32, 0, 0, 1, 2),
            ]
            transition = env.step(Action.SHOOT)
            self.session.status.side_effect = None
            self.session.status.return_value = (32, 0, 0, 1, 2)
            self.assertEqual(transition.next_observation.stage, 2)
            self.assertEqual(transition.frames, 32)

    def test_loading_during_stop_skips_escape(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.side_effect = [(10, 0, 0, 1, 1), (0, 0, 0, 1, 1)]
            env.stop()
            self.session.set_input.assert_called_once_with(Action.NONE)
            self.session.stop.assert_called_once()

    def test_interrupted_deferred_setup_detaches_without_escape(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (12000, 3, 0, 2, 3)
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.return_value = (30, 0, 0, 2, 4)
            with patch("auto_th11.env.time.sleep", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    env.step(Action.LEFT)
            self.assertFalse(getattr(caught.exception, "__notes__", ()))
            self.session.set_input.assert_called_once_with(Action.NONE)
            self.session.stop.assert_called_once()

    def test_stage_changed_during_decision_skips_stale_action(self) -> None:
        self.session.set_input.side_effect = self.apply
        self.session.status.return_value = (1000, 3, 0, 1, 1)
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.return_value = (31, 0, 0, 1, 2)
            transition = env.step(Action.LEFT)
            self.session.set_input.assert_not_called()
            self.assertEqual(transition.action, Action.NONE)
            self.assertEqual(transition.frames, 31)

    def test_cleanup_timeout_does_not_replace_transition_error(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.status.return_value = (1, 0, 0, 1, 3)
            with patch.object(Th11Env, "_toggle", side_effect=TimeoutError("pause failed")):
                with self.assertRaisesRegex(RuntimeError, "Unexpected TH11 stage change") as caught:
                    env.step(Action.LEFT)
            self.assertIn("pause failed", caught.exception.__notes__[0])
            self.session.stop.assert_called_once()

    def test_zero_clock_timeout_never_sends_escape(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.return_value = (0, 0, 0, 1, 1)
            with patch("auto_th11.env.time.monotonic", side_effect=[0, 0, 11]):
                with self.assertRaisesRegex(TimeoutError, "stage transition timed out"):
                    env.step(Action.SHOOT)
            self.session.set_input.assert_called_once_with(Action.NONE)
            self.session.stop.assert_called_once()

    def test_clock_reset_during_hold_is_not_a_polling_timeout(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()

            def reset_on_left(action: Action) -> None:
                if action == Action.LEFT:
                    self.session.status.return_value = (2, 0, 0, 1, 1)
                else:
                    self.apply(action)

            self.session.set_input.side_effect = reset_on_left
            with self.assertRaisesRegex(RuntimeError, "stage clock reset: 10 -> 2"):
                env.step(Action.LEFT)
            self.session.stop.assert_called_once()
            self.assertEqual(self.session.status.return_value, (2, 3, 0, 1, 1))

    def test_long_stall_waits_for_one_real_frame_without_resampling(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.snapshot.reset_mock()
            self.session.set_input.reset_mock()
            frozen = (10, 0, 0, 1, 1)
            resumed = (11, 0, 0, 1, 1)
            with (
                patch.object(self.session, "status", return_value=frozen, side_effect=[frozen] * 3 + [resumed] * 3),
                patch("auto_th11.env.time.monotonic", side_effect=[0, 0.01, 1, 29.9]),
                patch("auto_th11.env.time.sleep") as sleep,
            ):
                transition = env.step(Action.SHOOT)
            self.assertEqual(sleep.call_args_list, [call(0.001), call(0.010), call(0.010)])
            self.assertEqual(transition.next_observation.clock, 11)
            self.assertEqual(transition.frames, 1)
            self.assertEqual(env.frames, 1)
            self.session.snapshot.assert_called_once_with()
            self.session.stop.assert_not_called()
            self.assertEqual(self.session.set_input.call_args_list, [call(Action.SHOOT)] * 3 + [call(Action.NONE)])

    def test_pause_during_long_stall_never_resumes_the_game(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.set_input.reset_mock()
            self.session.status.side_effect = [(10, 0, 0, 1, 1), (10, 3, 0, 1, 1), (10, 3, 0, 1, 1)]
            with patch("auto_th11.env.time.monotonic", side_effect=[0, 2]):
                with self.assertRaisesRegex(RuntimeError, "Unexpected TH11 menu"):
                    env.step(Action.SHOOT)
            self.assertNotIn(call(Action.ESCAPE), self.session.set_input.call_args_list)
            self.session.set_input.assert_called_with(Action.NONE)
            self.session.stop.assert_called_once()
            self.assertEqual(env.frames, 0)

    def test_stalled_clock_reports_state_and_releases_input(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            with patch("auto_th11.env.time.monotonic", side_effect=[0, 0.01, 30, 30, 30]):
                with self.assertRaisesRegex(TimeoutError, "stalled for 30s.*clock=10"):
                    env.step(Action.SHOOT)
            self.assertEqual(env.frames, 0)
            self.assertEqual(self.session.status.return_value, (10, 3, 0, 1, 1))
            self.session.stop.assert_called_once()
            self.session.set_input.assert_called_with(Action.NONE)

    def test_stalled_hold_refreshes_polling(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            attempts = 0

            def stall_once(action: Action) -> None:
                nonlocal attempts
                if action == Action.LEFT:
                    attempts += 1
                    if attempts == 1:
                        return
                self.apply(action)

            self.session.set_input.side_effect = stall_once
            with patch("auto_th11.env.time.monotonic", side_effect=[0, 0.01, 0.06]):
                self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.assertEqual(attempts, 2)

    def test_failed_start_retries_detach_without_input(self) -> None:
        self.session.start.side_effect = RuntimeError("Failed to detach TH11 input")
        self.session.stop.side_effect = [RuntimeError("retry failed"), None]
        with Th11Env() as env:
            with self.assertRaisesRegex(RuntimeError, "Failed to detach") as caught:
                env.reset()
            self.session.stop.assert_called_once_with()
            self.session.set_input.assert_not_called()
            self.assertIn("retry failed", caught.exception.__notes__[0])
            with self.assertRaisesRegex(RuntimeError, "already active"):
                env.reset()
            env.stop()
            self.assertEqual(self.session.stop.call_count, 2)
            self.session.set_input.assert_not_called()

    def test_close_can_retry_detach(self) -> None:
        self.session.set_input.side_effect = self.apply
        env = Th11Env()
        env.reset()
        self.session.stop.side_effect = [RuntimeError, None]
        with self.assertRaises(RuntimeError):
            env.stop()
        env.close()
        self.assertEqual(self.session.stop.call_count, 2)

    def test_interrupt_clears_input_and_detaches(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            with self.assertRaises(KeyboardInterrupt):
                env.step(Action.RIGHT)
            self.session.set_input.assert_called_with(Action.NONE)
            self.session.stop.assert_called_once()
