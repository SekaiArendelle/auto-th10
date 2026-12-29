import unittest
from ctypes import c_float
from math import isfinite
from struct import pack, unpack
from dataclasses import replace
from unittest import mock

from auto_th import Action, ContactEnemy, EnemyLaser, Observation, PickupEffect
from auto_th15 import Th15Env, env, session
from training import dodging
from training.policy import EvasivePolicy


PAUSED = session.Status(100, 1, 2, 0, 0x100, True, 1, 6, 0)
PLAYING = replace(PAUSED, clock=101, menu=0, page=0)
SNAPSHOT: session.Snapshot = (100, 125, 400, 2, 1, 0, 400, (), (), (), (), (), (1, 101, 0, True))


class Th15ProjectionTests(unittest.TestCase):
    def test_regular_difficulties_support_pause_play_and_chapter_failure(self) -> None:
        for difficulty in range(4):
            with self.subTest(difficulty=difficulty):
                paused = replace(PAUSED, difficulty=difficulty)
                playing = replace(PLAYING, difficulty=difficulty)
                failed = replace(playing, menu=2, page=2)
                self.assertTrue(paused.supported)
                self.assertTrue(paused.resumable)
                self.assertTrue(playing.playing)
                self.assertTrue(failed.failed)
                native = mock.Mock()
                native.snapshot.return_value = SNAPSHOT
                with mock.patch.object(session, "status", return_value=playing):
                    self.assertEqual(session.sample(native).state, playing)

    def test_unsupported_states_do_not_become_resumable(self) -> None:
        for changes in (
            {"difficulty": -1}, {"difficulty": 4}, {"mode": 0},
            {"stage": 0}, {"stage": 7}, {"loaded": False},
        ):
            with self.subTest(changes=changes):
                state = replace(PAUSED, **changes)
                self.assertFalse(state.supported)
                self.assertFalse(state.resumable)
                self.assertFalse(replace(state, menu=0).playing)
                self.assertFalse(replace(state, menu=2, page=2).failed)

    def test_native_geometry_and_resources(self) -> None:
        observation = session.project((
            *SNAPSHOT[:7],
            ((0, 50, 0), (10, 80, 0)),
            ((0, 50, 8, 8, 0),),
            ((1, 2, 4, 0, 3, 4, 0x10, True), (0, 0, 10, 10, 0, 0, 0, False)),
            ((5, 10, 12, 70, 0.5, 7, 1, 0, 0, 0, 0, 0, 0, 0),),
            ((3, 4, 3, 4),),
            SNAPSHOT[-1],
        ))
        self.assertEqual(observation.score, 1000)
        self.assertEqual(observation.inventory.power, 1.25)
        self.assertEqual(observation.enemies, (ContactEnemy(0, 50, 8, 8, 4), ContactEnemy(10, 80, 0, 0, None)))
        bullet, = observation.enemy_bullets
        self.assertEqual((bullet.width, bullet.height, bullet.dx, bullet.dy, bullet.circular), (8, 8, 3, 4, True))
        self.assertEqual(observation.enemy_lasers, (EnemyLaser(5, 10, 24, 70, 0.5),))
        self.assertEqual(observation.pickups[0].effects, PickupEffect.POWER | PickupEffect.SCORE)

    def test_native_scaled_shapes_and_untracked_lasers(self) -> None:
        bullets = ((0, 1, 6, 9, 1, 2, 0x42, True), (0, 1, 6, 9, 1, 2, 0x52, True))
        lasers = tuple((i, 10, 12, 70, 0.5, 7, kind, 0, 0, 0, 0, 0, 0, 0) for i, kind in enumerate((1, 2, 2)))
        view = session.project((*SNAPSHOT[:9], bullets, lasers, *SNAPSHOT[11:]))
        self.assertEqual([(b.width, b.height, b.circular) for b in view.enemy_bullets], [
            (6, 9, False), (12, 12, True),
        ])
        self.assertEqual(view.enemy_lasers, tuple(EnemyLaser(i, 10, 24, 70, 0.5) for i in range(3)))

    def test_parallel_lines_move_independently_despite_duplicate_ids(self) -> None:
        def line(slot: int, age: int, x: float, y: float, length: float) -> session.LaserRow:
            return x, y, 8, length, 0, 0, 0, slot, age, 6 if length < 300 else 0, 300, 6, 0, 0

        prior = session.project((*SNAPSHOT[:10], (
            line(1, 53, -174, 393, 300), line(2, 27, -192, 409, 162),
        ), *SNAPSHOT[11:]))
        current = session.project((*SNAPSHOT[:10], (
            line(2, 29, -192, 408, 174), line(1, 55, -162, 394, 300),
        ), *SNAPSHOT[11:]))
        paths = dodging.laser_paths(current, prior.enemy_lasers, 2, 12, 0)
        self.assertEqual(len(paths), 2)
        self.assertEqual(current.enemy_lasers[0].width, 16)
        self.assertTrue(dodging.beam_hit(paths[1:], 180, 400, 12, 0))
        self.assertFalse(dodging.beam_hit(paths[1:], -140, 400, 12, 0))
        self.assertTrue(dodging.beam_hit(paths[:1], 0, 407, 3, 0))
        self.assertFalse(dodging.beam_hit(paths[:1], 1, 407, 3, 0))
        # Same address after reuse must not inherit a previous line's drift.
        reused = session.project((*SNAPSHOT[:10], (line(1, 3, -90, 400, 18),), *SNAPSHOT[11:]))
        paths = dodging.laser_paths(reused, current.enemy_lasers, 1, 4, 0)
        self.assertTrue(dodging.beam_hit(paths, -50, 400, 4, 0))

    def test_extension_cap_starts_translation_without_losing_drift(self) -> None:
        for direction in (-1, 1):
            for limit, inset in ((300, 0.0), (300, 0.125), (303, 0.125)):
                def observation(age: int) -> Observation:
                    def f32(value: float) -> float:
                        return unpack("f", pack("f", value))[0]

                    raw_length = min(limit, age * 6)
                    full_age = (limit + 5) // 6
                    length = raw_length * (0.8 if inset else 1)
                    x = direction * (-192 + max(0, age - full_age) * 6 + length * inset)
                    y = 350 + direction * (age - 47) * 0.5
                    row: session.LaserRow = (
                        f32(x), f32(y), 8, f32(length), 0 if direction == 1 else 3.141592653589793,
                        0, 0, 1, age, f32((4.8 if inset else 6) if age < full_age else 0),
                        f32(limit * (0.8 if inset else 1)), direction * 6, 0, inset,
                    )
                    return session.project((*SNAPSHOT[:10], (row,), *SNAPSHOT[11:]))

                for age in (47, 48, 49, 50, 51, 53, 55):
                    fresh = observation(age)
                    fresh_paths = dodging.laser_paths(fresh, (), 0, 12, 0)
                    self.assertEqual(len(fresh_paths), 1)
                    for frame, segment in enumerate(fresh_paths[0].segments, 1):
                        # Native axial motion works even without history;
                        # extra scripted Y drift needs a second sample.
                        self.assertAlmostEqual(segment[0], observation(age + frame).enemy_lasers[0].x,
                                               delta=0.001)
                        self.assertAlmostEqual(segment[1], fresh.enemy_lasers[0].y, delta=0.001)
                    for elapsed in (1, 5):
                        with self.subTest(direction=direction, limit=limit, inset=inset, age=age, elapsed=elapsed):
                            current, prior = observation(age), observation(age - elapsed)
                            paths = dodging.laser_paths(current, prior.enemy_lasers, elapsed, 12, 0)
                            self.assertEqual(len(paths), 1)
                            for frame, segment in enumerate(paths[0].segments, 1):
                                expected, = observation(age + frame).enemy_lasers
                                self.assertAlmostEqual(segment[0], expected.x, delta=0.001)
                                self.assertAlmostEqual(segment[1], expected.y)
                                self.assertAlmostEqual(segment[4], expected.height, delta=0.001)

    def test_infinite_schedule_against_native_update_order(self) -> None:
        # Synthetic oracle transcribed from 4459d6..445a97 and manager
        # 441873..4418ca, NOT from the schedule arithmetic under test.
        # Each sample is AFTER the manager advances the phase clocks.
        def reduced(width: float) -> float:
            return (c_float(width / 2).value if width <= 32 else
                    c_float(width - c_float(c_float(width + 16).value / 3).value).value)

        for warning, ramp, active, fade in ((-1, -1, -1, -1), (0, 0, 0, 0), (2, 0, 0, 2), (0, 1, 1, 0),
                                             (2, 3, 4, 2), (20, 30, 60, 30)):
            for full in (8, 31, 32, 33, 48, 96, 106):
                phase, timer, width = 3, 0, 2.0
                samples: list[session.LaserRow | None] = []
                for _ in range(max(0, warning) + max(1, ramp) + max(0, active) + max(0, fade) + 12):
                    samples.append(session.LaserRow(
                        0, 400, reduced(width), 90, 0, 0, 1, 0xb000, 0, 0, 0, 0, 0, 0,
                        phase, timer, float(timer), warning, ramp, active, fade, full, width, 1,
                    ) if phase else None)
                    if phase == 3:
                        if timer >= warning:
                            phase, timer = 4, 0  # Width retained; no fallthrough.
                    else:
                        if phase == 4:
                            if timer < ramp:
                                width = c_float(c_float(full * float(timer)).value / c_float(ramp).value).value
                            else:
                                phase, timer, width = 2, 0, full
                        if phase == 2 and timer >= active:
                            phase, timer = 5, 0  # Fallthrough, including active=0.
                        if phase == 5:
                            if timer >= fade:
                                phase = 0
                            else:
                                width = c_float(full - c_float(
                                    c_float(full * float(timer)).value / c_float(fade).value).value).value
                    timer += 1

                def view(index: int) -> Observation:
                    row = samples[index]
                    return session.project((*SNAPSHOT[:10], (row,) if row else (), *SNAPSHOT[11:]))

                for index, row in enumerate(samples[:-8]):
                    if row is None:
                        continue
                    current = view(index)
                    laser, = current.enemy_lasers
                    self.assertEqual(laser.active, row.phase in (2, 4))
                    self.assertEqual(laser.width, row.width * 2)
                    for elapsed in (0, 1, 5, 40):
                        prior = view(index - elapsed).enemy_lasers if 0 < elapsed <= index else ()
                        paths = dodging.laser_paths(current, prior, elapsed, 8, 0)
                        for frame in range(1, 9):
                            expected = samples[index + frame]
                            collides = expected is not None and expected.phase in (2, 4)
                            with self.subTest(timing=(warning, ramp, active, fade), full=full,
                                              index=index, elapsed=elapsed, frame=frame):
                                self.assertEqual(dodging.beam_hit(paths, 40, 400, frame, 0), collides)
                                if collides:
                                    # Reduced-width interpolation is conservative,
                                    # not an exact native width model for wide beams.
                                    self.assertTrue(dodging.beam_hit(paths, 40, 400 + expected.width / 2,
                                                                    frame, 0))
                                    self.assertGreaterEqual(paths[0].segments[frame - paths[0].first][5],
                                                            expected.width / 2)
                                else:
                                    self.assertFalse(dodging.beam_hit(paths, 40, 400, frame, 0))

    def test_infinite_float32_target_boundary_active_and_warning(self) -> None:
        # Actual native half width, not the ideal real-number reduction.
        point_y = 29.33333396911621
        for phase, timer, future in ((2, 1, 1), (3, 0, 33)):
            row = session.LaserRow(0, 0, 58.66666793823242, 90, 0, 0, 1, 0xb000,
                                   0, 0, 0, 0, 0, 0,
                                   phase, timer, float(timer), 2, 30, 60, 30, 96, 96, 1)
            if phase == 3:
                row = row._replace(width=1, raw_width=2)
            view = session.project((*SNAPSHOT[:5], 40, point_y, *SNAPSHOT[7:10],
                                    (row,), *SNAPSHOT[11:]))
            paths = dodging.laser_paths(view, (), 0, future, 0)
            with self.subTest(phase=phase):
                self.assertTrue(dodging.beam_hit(paths, 40, point_y, future, 0))

    def test_infinite_float32_ramp_envelope_without_tolerance(self) -> None:
        # Independent instruction-level oracle, including int->float divisor.
        def reduce_native(width: float) -> float:
            if width < 32:
                return c_float(width * 0.5).value
            added = c_float(width + 16).value
            divided = c_float(added / 3).value
            return c_float(width - divided).value

        for full in (0, 2**-149, 2**-126, 0.1, 31, 32, 33, 48, 96, 106, 1e30, 3.4e38):
            full = c_float(full).value
            for ramp in (1, 2, 3, 7, 30, 127, 257, 65537, 16777217, 2147483647):
                # Include all small ramp ticks, threshold neighbours and
                # scattered large ticks, without constructing billion-frame paths.
                ticks = set(range(min(ramp, 260))) | {ramp // 2, ramp - 1, ramp}
                target = session._infinite_width(full, ramp)
                self.assertTrue(isfinite(target))
                for tick in sorted(ticks):
                    time = c_float(tick).value
                    product = c_float(full * time).value
                    visual = full if tick == ramp else c_float(product / c_float(ramp).value).value
                    reduced = reduce_native(visual)
                    # Overflow in the actual native product leads to inf-inf
                    # (NaN), not a finite collision width to enclose.
                    if not isfinite(reduced):
                        continue
                    shared_half = target * min(1, time / ramp) / 4
                    with self.subTest(full=full, ramp=ramp, tick=tick):
                        self.assertGreaterEqual(shared_half, reduced / 2)
                if full == 0:
                    self.assertEqual(target, 0)
                elif full >= 31:
                    # Only numerical rounding slack, not a hidden pixel margin.
                    self.assertLess(target - 2 * reduce_native(full), full * 0.000002)

    def test_infinite_nonunit_or_divergent_clocks_keep_future_envelope(self) -> None:
        for speed, time in ((0, 7.0), (0.5, 7.5), (2, 7.0), (1, 7.25)):
            row = session.LaserRow(0, 400, 1, 90, 0, 0, 1, 0xb000, 0, 0, 0, 0, 0, 0,
                                   3, 7, time, 20, 30, 60, 30, 48, 2, speed)
            observation = session.project((*SNAPSHOT[:10], (row,), *SNAPSHOT[11:]))
            laser, = observation.enemy_lasers
            self.assertFalse(laser.active)
            self.assertEqual((laser.schedule.start, laser.schedule.end, laser.schedule.widening), (1, 2**31, 0))
            paths = dodging.laser_paths(observation, (), 0, 60, 0)
            self.assertTrue(dodging.beam_hit(paths, 40, 408, 1, 0))
            self.assertTrue(dodging.beam_hit(paths, 40, 408, 60, 0))

    def test_infinite_overdue_phase_boundaries_and_fade(self) -> None:
        for phase, timer, start, end in ((3, 25, 1, 91), (4, 35, -34, 61), (2, 65, -94, 1)):
            row = session.LaserRow(0, 400, 1, 90, 0, 0, 1, 0xb000, 0, 0, 0, 0, 0, 0,
                                   phase, timer, float(timer), 20, 30, 60, 30, 48, 2, 1)
            plan = session._laser(row).schedule
            self.assertEqual((plan.start, plan.end), (start, end))
        fade = row._replace(phase=5)
        self.assertFalse(session._laser(fade).active)
        self.assertIsNone(session._laser(fade).schedule)

    def test_bomb_fragments_and_full_bombs_are_not_power(self) -> None:
        items = tuple((0, 400, kind, 1) for kind in (1, 2, 3, 4, 5, 6, 7, 8, 99))
        view = session.project((*SNAPSHOT[:-2], items, SNAPSHOT[-1]))
        self.assertEqual([p.effects for p in view.pickups], [
            PickupEffect.POWER | PickupEffect.SCORE, PickupEffect.SCORE, PickupEffect.POWER | PickupEffect.SCORE,
            PickupEffect.LIFE, PickupEffect.LIFE, PickupEffect.BOMB_RESERVE, PickupEffect.BOMB_RESERVE,
            PickupEffect.POWER, PickupEffect.NONE,
        ])

        capped = session.project((*SNAPSHOT[:3], 8, *SNAPSHOT[4:-2], items, SNAPSHOT[-1]))
        self.assertTrue(capped.pickups[3].replenishes_bomb_reserve)
        self.assertFalse(capped.pickups[4].replenishes_bomb_reserve)

    def test_contact_only_hazard_and_custom_contact_aim_point(self) -> None:
        raw = (*SNAPSHOT[:7], ((10, 80, 0),), ((0, 50, 8, 8, 0), (10, 80, 8, 8, 2)), *SNAPSHOT[9:])
        self.assertEqual(session.project(raw).enemies, (
            ContactEnemy(0, 50, 8, 8, 4), ContactEnemy(10, 80, 0, 0, None),
        ))

    def test_rescue_window_and_bomb_gate(self) -> None:
        for state, age, gate, stock, remaining, ready in (
            (1, 101, True, 1, 0, True),
            (4, 0, True, 1, 8, True),
            (4, 7, True, 1, 1, True),
            (4, 8, True, 1, 0, False),
            (4, -1, True, 1, 0, False),
            (4, 1, False, 1, 7, False),
            (4, 1, True, 0, 7, True),
            (2, 1, True, 1, 0, False),
        ):
            with self.subTest(state=state, age=age, gate=gate, stock=stock):
                raw = (*SNAPSHOT[:4], stock, *SNAPSHOT[5:-1], (state, age, 6 - age, gate))
                view = session.project(raw)
                self.assertEqual(view.inventory.deathbomb_frames, remaining)
                self.assertEqual(view.inventory.bomb_ready, ready)
                self.assertEqual(view.inventory.invulnerable_frames, max(0, 6 - age))
                action = EvasivePolicy().decide(view)
                self.assertEqual(bool(action & Action.BOMB), bool(remaining and ready and stock))

    def test_sampling_retries_on_frame_boundary(self) -> None:
        native = mock.Mock()
        following = replace(PLAYING, clock=102)
        native.snapshot.return_value = SNAPSHOT
        with mock.patch.object(session, "status", side_effect=[PLAYING, following, following, following]):
            frame = session.sample(native)
        self.assertEqual(frame.state, following)
        self.assertEqual(native.snapshot.call_count, 2)


class Th15EnvTests(unittest.TestCase):
    def setUp(self) -> None:
        native = self.enterContext(mock.patch.object(env._native, "Session"))
        self.native = native.return_value
        self.sleep = self.enterContext(mock.patch.object(env.time, "sleep"))
        self.status = self.enterContext(mock.patch.object(env, "status"))
        self.status.return_value = PAUSED
        self.sample = self.enterContext(mock.patch.object(env, "sample"))
        self.view = session.project(SNAPSHOT)
        self.game = Th15Env()
        self.addCleanup(self.game.close)

    def start(self) -> None:
        self.status.side_effect = [PAUSED, PAUSED, replace(PAUSED, page=16), PLAYING]
        self.sample.return_value = session.Frame(PLAYING, self.view)
        self.assertEqual(self.game.reset().state, PLAYING)
        self.status.side_effect = None
        self.assertEqual(self.native.set_input.call_args_list, [mock.call(Action.SHOOT), mock.call(Action.NONE)])
        self.native.set_input.reset_mock()

    def test_non_easy_resume_step_and_pause(self) -> None:
        for difficulty in (1, 2, 3):
            with self.subTest(difficulty=difficulty):
                self.native.reset_mock()
                paused = replace(PAUSED, difficulty=difficulty)
                playing = replace(PLAYING, difficulty=difficulty)
                after = replace(playing, clock=103)
                self.status.side_effect = [
                    paused, paused, playing, playing, after, after, after, replace(after, menu=1, page=6),
                ]
                self.sample.side_effect = [session.Frame(state, self.view) for state in (playing, after)]
                with Th15Env() as game:
                    self.assertEqual(game.reset().state, playing)
                    result = game.step(Action.LEFT)
                    self.assertEqual(result.next_observation.state, after)
                    self.assertEqual(result.frames, 2)
                    self.assertFalse(result.terminated)
                self.assertEqual(self.native.set_input.call_args_list, [
                    mock.call(Action.SHOOT), mock.call(Action.NONE),
                    mock.call(Action.LEFT), mock.call(Action.NONE), mock.call(Action.NONE),
                    mock.call(Action.ESCAPE), mock.call(Action.NONE),
                ])
                self.native.stop.assert_called_once_with()
                self.native.close.assert_called_once_with()
        self.status.side_effect = None
        self.status.return_value = PAUSED

    def test_unsupported_start_rejected_before_attaching_input(self) -> None:
        for changes in (
            {"difficulty": -1}, {"difficulty": 4}, {"mode": 0},
            {"stage": 0}, {"stage": 7}, {"loaded": False}, {"cursor": 1}, {"page": 7},
        ):
            with self.subTest(changes=changes):
                state = replace(PAUSED, **changes)
                self.status.return_value = state
                with self.assertRaisesRegex(RuntimeError, "Return to Game") as error:
                    self.game.reset()
                self.assertIn(str(state), str(error.exception))
                self.native.start.assert_not_called()
                self.native.set_input.assert_not_called()

    def test_resume_step_and_pause(self) -> None:
        self.start()
        after = replace(PLAYING, clock=103, chapter=3)
        paused = replace(after, menu=1, page=6)
        self.status.side_effect = [PLAYING, after, after, after, paused]
        self.sample.return_value = session.Frame(after, self.view)
        action = Action.LEFT | Action.FOCUS | Action.SHOOT
        result = self.game.step(action)
        self.assertEqual((result.action, result.frames, self.game.frames), (action, 2, 2))
        self.game.close()
        self.assertEqual(self.native.set_input.call_args_list, [
            mock.call(action), mock.call(Action.NONE), mock.call(Action.NONE),
            mock.call(Action.ESCAPE), mock.call(Action.NONE),
        ])
        self.native.stop.assert_called_once_with()
        self.native.close.assert_called_once_with()

    def test_failed_chapter_is_terminal_without_menu_input(self) -> None:
        self.start()
        failed = replace(PLAYING, clock=102, menu=2, page=2)
        self.status.return_value = failed
        self.sample.return_value = session.Frame(failed, self.view)
        result = self.game.step(Action.SHOOT)
        self.assertTrue(result.terminated)
        self.assertEqual(result.action, Action.NONE)
        self.native.set_input.assert_called_once_with(Action.NONE)
        self.native.stop.assert_called_once_with()

    def test_failure_while_action_is_held_releases_without_retry(self) -> None:
        self.start()
        failed = replace(PLAYING, clock=102, menu=2, page=6)
        self.status.side_effect = [PLAYING, failed, failed]
        self.sample.return_value = session.Frame(failed, self.view)
        result = self.game.step(Action.RIGHT)
        self.assertTrue(result.terminated)
        self.assertEqual((result.action, result.frames), (Action.RIGHT, 1))
        self.assertEqual(self.native.set_input.call_args_list, [
            mock.call(Action.RIGHT), mock.call(Action.NONE), mock.call(Action.NONE),
        ])
        self.native.stop.assert_called_once_with()

    def test_interrupted_action_is_released_and_game_paused(self) -> None:
        self.start()
        self.status.side_effect = [PLAYING, PLAYING, PLAYING, PAUSED]
        self.sleep.side_effect = [KeyboardInterrupt, None]
        with self.assertRaises(KeyboardInterrupt):
            self.game.step(Action.RIGHT)
        self.assertEqual(self.native.set_input.call_args_list, [
            mock.call(Action.RIGHT), mock.call(Action.NONE), mock.call(Action.NONE),
            mock.call(Action.ESCAPE), mock.call(Action.NONE),
        ])
        self.native.stop.assert_called_once_with()

    def test_resume_can_end_immediately_without_gameplay_input(self) -> None:
        failed = replace(PLAYING, menu=2, page=6)
        self.status.side_effect = [PAUSED, PAUSED, failed, failed, failed]
        self.sample.return_value = session.Frame(failed, self.view)
        self.game.reset()
        self.assertTrue(self.game.step(Action.RIGHT).terminated)
        self.assertEqual(self.native.set_input.call_args_list, [
            mock.call(Action.SHOOT), mock.call(Action.NONE), mock.call(Action.NONE),
        ])

    def test_input_error_is_not_masked_by_failed_release(self) -> None:
        self.start()
        original = OSError("keyboard queue rejected input")
        self.status.return_value = PLAYING
        self.native.set_input.side_effect = [original, RuntimeError("not started"), RuntimeError("not started")]
        with self.assertRaises(OSError) as error:
            self.game.step(Action.RIGHT)
        self.assertIs(error.exception, original)
        self.assertIn("key release", original.__notes__[0])
        self.native.stop.assert_called_once_with()

    def test_interrupted_action_is_not_masked_by_failed_release(self) -> None:
        self.start()
        interrupted = KeyboardInterrupt()
        self.status.return_value = PAUSED
        self.status.side_effect = [PLAYING, PAUSED]
        self.sleep.side_effect = interrupted
        self.native.set_input.side_effect = [None, RuntimeError("release failed"), None]
        with self.assertRaises(KeyboardInterrupt) as error:
            self.game.step(Action.RIGHT)
        self.assertIs(error.exception, interrupted)
        self.assertIn("release failed", interrupted.__notes__[0])
        self.native.stop.assert_called_once_with()

    def test_stage_change_releases_input_and_continues_until_stopped(self) -> None:
        self.start()
        loading = replace(PLAYING, stage=2)
        next_stage = replace(loading, clock=5)
        self.status.side_effect = [PLAYING, loading, replace(loading, loaded=False), next_stage]
        self.sample.return_value = session.Frame(next_stage, self.view)
        result = self.game.step(Action.SHOOT)
        self.assertFalse(result.terminated)
        self.assertFalse(result.cleared)
        self.assertEqual(result.next_observation.state, next_stage)
        self.assertEqual(result.frames, 5)
        self.assertEqual(self.native.set_input.call_args_list, [mock.call(Action.SHOOT), mock.call(Action.NONE)])
        self.native.stop.assert_not_called()

        after = replace(next_stage, clock=6)
        paused = replace(after, menu=1, page=6)
        self.status.side_effect = [next_stage, after, after, after, paused]
        self.sample.return_value = session.Frame(after, self.view)
        following = self.game.step(Action.LEFT)
        self.assertEqual(following.observation, result.next_observation)
        self.assertEqual((following.frames, self.game.frames), (1, 6))
        self.game.stop()
        self.assertEqual(self.native.set_input.call_args_list[2:], [
            mock.call(Action.LEFT), mock.call(Action.NONE), mock.call(Action.NONE),
            mock.call(Action.ESCAPE), mock.call(Action.NONE),
        ])

    def test_stage_changes_during_snapshot(self) -> None:
        self.start()
        loading = replace(PLAYING, stage=2, loaded=False, clock=0)
        ready = replace(loading, loaded=True, clock=2)
        self.status.side_effect = [PLAYING, replace(PLAYING, clock=102), ready]
        self.sample.side_effect = [session.SceneChanged(loading), session.Frame(ready, self.view)]
        result = self.game.step(Action.RIGHT)
        self.assertFalse(result.terminated)
        self.assertEqual(result.next_observation.state, ready)
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_clock_zero_during_snapshot_after_stage_number_already_changed(self) -> None:
        self.start()
        second = replace(PLAYING, stage=2, clock=50)
        early = replace(PLAYING, stage=3, chapter=81, clock=1)
        zero = replace(early, clock=0)
        ready = replace(early, chapter=0, clock=3)
        self.status.side_effect = [second, early, early, replace(early, clock=2), zero, ready]
        self.sample.side_effect = [
            session.Frame(second, self.view), session.Frame(early, self.view),
            session.SceneChanged(zero), session.Frame(ready, self.view),
        ]
        self.game.step(Action.LEFT)
        self.game.step(Action.LEFT)
        result = self.game.step(Action.RIGHT)
        self.assertFalse(result.terminated)
        self.assertEqual(result.next_observation.state, ready)
        self.assertEqual(result.frames, 3)
        self.assertEqual(self.native.set_input.call_args_list, [mock.call(Action.RIGHT), mock.call(Action.NONE)])
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_same_stage_clock_reset_can_skip_zero_before_action(self) -> None:
        paused = replace(PAUSED, stage=4)
        fourth = replace(PLAYING, stage=4)
        early = replace(PLAYING, stage=5, chapter=81, clock=8)
        ready = replace(early, clock=1)
        self.status.side_effect = [paused, paused, fourth, early, ready]
        self.sample.side_effect = [session.Frame(s, self.view) for s in (fourth, early, ready)]
        self.game.reset()
        self.native.set_input.reset_mock()
        self.game.step(Action.LEFT)
        result = self.game.step(Action.SHOOT)
        self.assertEqual((result.action, result.frames), (Action.NONE, 1))
        self.assertEqual(result.next_observation.state, ready)
        self.native.set_input.assert_not_called()
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_clock_reset_while_held_releases_before_resampling(self) -> None:
        self.start()
        early = replace(PLAYING, stage=2, clock=1)
        ready = replace(early, clock=2)
        self.status.side_effect = [early, ready, early, ready]
        self.sample.return_value = session.Frame(ready, self.view)
        self.game.step(Action.LEFT)
        self.sample.reset_mock()

        def retry_sample(native: object) -> session.Frame:
            self.assertEqual(self.native.set_input.call_args, mock.call(Action.NONE))
            if self.sample.call_count == 1:
                raise ReferenceError("managers loading")
            return session.Frame(ready, self.view)

        self.sample.side_effect = retry_sample
        result = self.game.step(Action.RIGHT)
        self.assertEqual((result.action, result.frames), (Action.RIGHT, 2))
        self.assertEqual(self.sample.call_count, 2)
        self.assertEqual(self.native.set_input.call_args_list, [mock.call(Action.RIGHT), mock.call(Action.NONE)])
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_positive_clock_reset_during_loading_snapshot(self) -> None:
        self.start()
        early = replace(PLAYING, stage=2, chapter=81, clock=8)
        reset = replace(early, clock=1)
        self.status.side_effect = [early]
        self.sample.side_effect = [session.Frame(reset, self.view), session.Frame(reset, self.view)]
        result = self.game.step(Action.SHOOT)
        self.assertEqual(result.next_observation.state, reset)
        self.assertEqual(result.frames, 1)
        self.native.set_input.assert_not_called()
        self.status.side_effect = None
        self.status.return_value = replace(reset, menu=1, page=6)

    def test_zero_clock_before_action_waits_without_pressing_keys(self) -> None:
        self.start()
        zero = replace(PLAYING, clock=0)
        ready = replace(PLAYING, clock=1)
        self.status.side_effect = [zero, replace(zero, loaded=False), ready]
        self.sample.return_value = session.Frame(ready, self.view)
        result = self.game.step(Action.SHOOT)
        self.assertEqual((result.action, result.frames), (Action.NONE, 1))
        self.native.set_input.assert_not_called()
        self.status.side_effect = None
        self.status.return_value = PAUSED

    def test_old_stage_zero_does_not_validate_stale_clock_in_new_stage(self) -> None:
        self.start()
        zero = replace(PLAYING, clock=0)
        stale = replace(PLAYING, stage=2)
        ready = replace(stale, clock=1)
        self.status.side_effect = [zero, stale, ready]
        self.sample.return_value = session.Frame(ready, self.view)
        result = self.game.step(Action.RIGHT)
        self.assertEqual(result.next_observation.state, ready)
        self.assertEqual(result.frames, 1)
        self.native.set_input.assert_not_called()
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_zero_clock_does_not_resume_a_menu(self) -> None:
        self.start()
        paused = replace(PAUSED, clock=0)
        self.status.return_value = paused
        self.sample.return_value = session.Frame(paused, self.view)
        with self.assertRaisesRegex(RuntimeError, "Unexpected TH15 scene"):
            self.game.step(Action.SHOOT)
        self.native.set_input.assert_called_once_with(Action.NONE)

    def test_stage_managers_can_load_after_player(self) -> None:
        self.start()
        early = replace(PLAYING, stage=2, clock=1)
        ready = replace(early, clock=2)
        self.status.side_effect = [PLAYING, replace(PLAYING, clock=102), early, ready]
        self.sample.side_effect = [ReferenceError(), ReferenceError(), session.Frame(ready, self.view)]
        result = self.game.step(Action.RIGHT)
        self.assertFalse(result.terminated)
        self.assertEqual(result.next_observation.state, ready)
        self.assertEqual(self.native.set_input.call_args_list, [mock.call(Action.RIGHT), mock.call(Action.NONE)])
        self.status.side_effect = None
        self.status.return_value = replace(ready, menu=1, page=6)

    def test_missing_managers_without_stage_change_propagates(self) -> None:
        self.start()
        after = replace(PLAYING, clock=102)
        self.status.side_effect = [PLAYING, after, after, PAUSED]
        self.sample.side_effect = ReferenceError("missing managers")
        with self.assertRaisesRegex(ReferenceError, "missing managers"):
            self.game.step(Action.RIGHT)

    def test_failure_on_first_sample_of_next_stage_is_not_a_clear(self) -> None:
        self.start()
        failed = replace(PLAYING, stage=2, clock=3, menu=2, page=2)
        self.status.side_effect = [failed, failed]
        self.sample.return_value = session.Frame(failed, self.view)
        result = self.game.step(Action.SHOOT)
        self.assertTrue(result.terminated)
        self.assertFalse(result.cleared)
        self.native.set_input.assert_called_once_with(Action.NONE)

    def test_refuses_retry_menu(self) -> None:
        self.status.return_value = replace(PAUSED, menu=2)
        with self.assertRaisesRegex(RuntimeError, "Return to Game"):
            self.game.reset()
        self.native.start.assert_not_called()
        self.native.set_input.assert_not_called()
