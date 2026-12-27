import unittest
from dataclasses import replace
from unittest.mock import patch

from auto_th import Action, Observation, Point
from fakes import make_bullet, make_snapshot
from training import dodging
from training.motion import STILL, MotionObserver
from training.policy import EvasivePolicy


def view(x: float, y: float) -> Observation:
    return make_snapshot(player=(x, y)).to_observation()


class MotionTests(unittest.TestCase):
    def test_preview_is_not_evidence_until_committed(self) -> None:
        observer = MotionObserver()
        observer.preview(view(0, 400), 0)
        observer.commit(Action.FOCUS | Action.RIGHT | Action.SHOOT)
        for _ in range(3):
            self.assertEqual(observer.preview(view(2, 398), 1), STILL)
        observer.commit(Action.LEFT)
        self.assertEqual(observer.preview(view(-2.5, 396), 1), Point(0, -2))
        observer.commit(Action.NONE)
        self.assertEqual(observer.preview(view(-2.5, 396), 1), STILL)

    def test_wall_only_censors_the_clipped_axis(self) -> None:
        observer = MotionObserver()
        for i in range(3):
            result = observer.preview(view(184, 400 - i), 1)
            observer.commit(Action.RIGHT)
        self.assertEqual(result, Point(0, -1))

    def test_elapsed_frames_are_not_held_input_frames(self) -> None:
        observer = MotionObserver()
        for i in range(4):
            result = observer.preview(view(0, 380 + 2 * i), 2)
            self.assertEqual(result, STILL)
            observer.commit(Action.DOWN | Action.FOCUS)

    def test_frozen_vertical_input_cannot_borrow_horizontal_confidence(self) -> None:
        observer = MotionObserver()
        for x in (0, 2, 4):
            observer.preview(view(x, 400), 1)
            observer.commit(Action.NONE)
        for x in (6, 8, 10):
            self.assertEqual(observer.preview(view(x, 400), 1), Point(2, 0))
            observer.commit(Action.DOWN | Action.FOCUS)

    def test_bomb_and_menu_commands_break_history(self) -> None:
        for action in (Action.BOMB, Action.ESCAPE):
            observer = MotionObserver()
            observer.preview(view(0, 400), 0)
            observer.commit(Action.NONE)
            observer.preview(view(1, 400), 1)
            observer.commit(action)
            self.assertEqual(observer.preview(view(2, 400), 1), STILL)

    def test_priority_tracks_player_stopped_at_wall(self) -> None:
        snapshot = replace(view(182, 390), enemy_bullets=(
            make_bullet(174, 390, dy=0), make_bullet(184, 366, dy=2),
        ))
        best, = dodging.boxes_from(snapshot, lead=1, limit=1, drift=Point(2, 0))
        self.assertEqual(best[0], 184)

    def test_discontinuities_do_not_propagate_drift(self) -> None:
        current = view(2, 400)
        for changed, elapsed in (
            (current, 0), (view(6, 400), 5), (view(90, 400), 1),
            (replace(current, inventory=replace(current.inventory, lives=1)), 1),
            (replace(current, inventory=replace(current.inventory, invulnerable_frames=30)), 1),
            (replace(current, inventory=replace(current.inventory, deathbomb_frames=3)), 1),
            (replace(current, movement=replace(current.movement, focus_speed=1.5)), 1),
        ):
            observer = MotionObserver()
            for i in range(2):
                observer.preview(view(i, 400), 1)
                observer.commit(Action.NONE)
            self.assertEqual(observer.preview(changed, elapsed), STILL)

    def test_normal_diagonals_never_learn_rounding_as_wind(self) -> None:
        observer = MotionObserver()
        for i in range(8):
            self.assertEqual(observer.preview(view(i * 1.414, 400 - i * 1.414), 1), STILL)
            observer.commit(Action.RIGHT | Action.UP | Action.FOCUS)

    def test_policy_compensates_only_for_observed_motion(self) -> None:
        policy = EvasivePolicy()
        for y in (394, 392):
            policy.recommend(view(0, y))
            policy.commit(Action.SHOOT)
        self.assertEqual(policy.recommend(view(0, 390)), Action.DOWN | Action.FOCUS | Action.SHOOT)
        policy.elapse(frames=1)
        self.assertEqual(policy.recommend(view(0, 390)), Action.FOCUS | Action.SHOOT)
        policy.reset()
        self.assertEqual(policy.recommend(view(0, 390)), Action.FOCUS | Action.SHOOT)

    def test_braking_releases_input_but_not_wind(self) -> None:
        policy = EvasivePolicy()
        for x in (-2, -1):
            policy.recommend(view(x, 400))
            policy.commit(Action.NONE)
        # A closing row forces consideration of short prefixes.
        bullets = tuple(make_bullet(x, 350, dy=10) for x in range(-80, 81, 6))
        with patch.object(dodging, "survival", wraps=dodging.survival) as walk:
            policy.recommend(replace(view(0, 400), enemy_bullets=bullets))
        brakes = [call.args[2:4] for call in walk.call_args_list if call.kwargs.get("elapsed")]
        self.assertTrue(brakes)
        self.assertEqual(set(brakes), {(1, 0)})

    def test_drift_changes_reach_and_priority_not_hazard_velocity(self) -> None:
        snapshot = replace(view(0, 390), enemy_bullets=(
            make_bullet(-10, 390, dy=0), make_bullet(20, 390, dy=0),
            make_bullet(dodging.SCAN_RADIUS + 10, 390, dy=0),
        ))
        drift = Point(2, 0)
        self.assertEqual(len(dodging.boxes_from(snapshot, drift=drift)), 3)
        self.assertEqual(len(dodging.boxes_from(snapshot, radius=dodging.SCAN_RADIUS, drift=drift)), 2)
        best, = dodging.boxes_from(snapshot, limit=1, drift=drift)
        self.assertEqual((best[0], best[4]), (20, 0))
