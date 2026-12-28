import unittest
from dataclasses import replace
from unittest import mock

from auto_th import Action, ContactEnemy, EnemyLaser, PickupEffect
from auto_th15 import Th15Env, env, session


PAUSED = session.Status(100, 1, 2, 0, 0x100, True, 1, 6, 0)
PLAYING = replace(PAUSED, clock=101, menu=0, page=0)
SNAPSHOT: session.Snapshot = (100, 125, 400, 2, 1, 0, 400, (), (), (), (), ())


class Th15ProjectionTests(unittest.TestCase):
    def test_native_geometry_and_resources(self) -> None:
        observation = session.project((
            *SNAPSHOT[:7],
            ((0, 50, 0), (10, 80, 0)),
            ((0, 50, 8, 8, 0),),
            ((1, 2, 4, 0, 3, 4, 0x10, True), (0, 0, 10, 10, 0, 0, 0, False)),
            ((5, 10, 12, 70, 0.5, 7, 1),),
            ((3, 4, 3, 4),),
        ))
        self.assertEqual(observation.score, 1000)
        self.assertEqual(observation.inventory.power, 1.25)
        self.assertEqual(observation.enemies, (ContactEnemy(0, 50, 8, 8, 4), ContactEnemy(10, 80, 0, 0, None)))
        bullet, = observation.enemy_bullets
        self.assertEqual((bullet.width, bullet.height, bullet.dx, bullet.dy, bullet.circular), (8, 8, 3, 4, True))
        self.assertEqual(observation.enemy_lasers, (EnemyLaser(5, 10, 24, 70, 0.5),))
        self.assertEqual(observation.pickups[0].effects, PickupEffect.POWER)

    def test_contact_only_hazard_and_custom_contact_aim_point(self) -> None:
        raw = (*SNAPSHOT[:7], ((10, 80, 0),), ((0, 50, 8, 8, 0), (10, 80, 8, 8, 2)), *SNAPSHOT[9:])
        self.assertEqual(session.project(raw).enemies, (
            ContactEnemy(0, 50, 8, 8, 4), ContactEnemy(10, 80, 0, 0, None),
        ))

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

    def test_stage_clear_releases_input_before_loading_and_pauses_next_stage(self) -> None:
        self.start()
        loading = replace(PLAYING, stage=2)
        next_stage = replace(loading, clock=5)
        paused = replace(next_stage, menu=1, page=6)
        self.status.side_effect = [PLAYING, loading, next_stage, next_stage, paused, paused]
        self.sample.return_value = session.Frame(paused, self.view)
        result = self.game.step(Action.SHOOT)
        self.assertTrue(result.terminated and result.cleared)
        self.assertEqual(result.next_observation.state, paused)
        self.assertEqual(self.native.set_input.call_args_list, [
            mock.call(Action.SHOOT), mock.call(Action.NONE), mock.call(Action.ESCAPE),
            mock.call(Action.NONE), mock.call(Action.NONE),
        ])

    def test_refuses_retry_menu(self) -> None:
        self.status.return_value = replace(PAUSED, menu=2)
        with self.assertRaisesRegex(RuntimeError, "Return to Game"):
            self.game.reset()
        self.native.start.assert_not_called()
        self.native.set_input.assert_not_called()
