import unittest
from unittest.mock import Mock, patch

from auto_th import Action, PickupEffect
from auto_th11 import Th11Env, snapshot


class Th11Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = Mock()
        self.session.status.return_value = (10, 3, 0, 1)
        self.session.snapshot.return_value = (
            3617, 24, 80, 20, 184, 400, 576, 256, [(1, 2, 10, 10)], [(3, 4, 4, 4, 1, 2)], [(1, 2, 1), (4, 5, 99)]
        )
        self.enterContext(patch("auto_th11._native.Session", return_value=self.session))
        self.enterContext(patch("auto_th11.time.sleep"))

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

    def test_inconsistent_frames_fail(self) -> None:
        self.session.status.side_effect = [(n, 0, 0, 1) for n in range(8)]
        with self.assertRaises(RuntimeError):
            snapshot(self.session)

    def test_wrong_pause_entry_never_attaches(self) -> None:
        self.session.status.return_value = (10, 3, 1, 1)
        with Th11Env() as env, self.assertRaises(RuntimeError):
            env.reset()
        self.session.start.assert_not_called()
        self.session.set_input.assert_not_called()

    def apply(self, action: Action) -> None:
        clock, menu, cursor, lives = self.session.status.return_value
        if action == Action.ESCAPE:
            self.session.status.return_value = (clock, 3 - menu, cursor, lives)
        elif action == Action.LEFT:
            self.session.status.return_value = (clock + 3, menu, cursor, lives)
        elif action == Action.RIGHT:
            raise KeyboardInterrupt

    def test_step_counts_actual_clock_and_closes_paused(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.session.set_input.assert_called_with(Action.NONE)
        self.assertEqual(self.session.status.return_value, (13, 3, 0, 1))
        self.session.stop.assert_called_once()
        env.close()
        self.session.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_delayed_decision_waits_for_a_frame_after_press(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            self.session.status.return_value = (12, 0, 0, 1)
            with patch("auto_th11.time.sleep") as wait:
                transition = env.step(Action.LEFT)
                wait.assert_called_once()
            self.assertEqual(transition.frames, 5)

    def test_clock_reset_during_hold_is_not_a_polling_timeout(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()

            def reset_on_left(action: Action) -> None:
                if action == Action.LEFT:
                    self.session.status.return_value = (0, 0, 0, 1)
                else:
                    self.apply(action)

            self.session.set_input.side_effect = reset_on_left
            with self.assertRaisesRegex(RuntimeError, "stage clock reset: 10 -> 0"):
                env.step(Action.LEFT)
            self.session.stop.assert_called_once()
            self.assertEqual(self.session.status.return_value, (0, 3, 0, 1))

    def test_stalled_clock_reports_state_and_releases_input(self) -> None:
        self.session.set_input.side_effect = self.apply
        with Th11Env() as env:
            env.reset()
            with patch("auto_th11.time.monotonic", side_effect=[0, 0.01, 1, 1, 1]):
                with self.assertRaisesRegex(TimeoutError, "stalled.*clock=10"):
                    env.step(Action.SHOOT)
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
            with patch("auto_th11.time.monotonic", side_effect=[0, 0.01, 0.06]):
                self.assertEqual(env.step(Action.LEFT).frames, 3)
            self.assertEqual(attempts, 2)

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
