import math
import unittest
from dataclasses import replace

from auto_th import Observation
from auto_th10 import Action, Point, Resource, ResourceKind, Snapshot
from fakes import make_bullet, make_enemy, make_laser, make_snapshot
from training import dodging
from training.policy import POLICIES, EvasivePolicy, FixedPolicy, RandomPolicy


def observe(snapshot: Snapshot) -> Observation:
    return snapshot.to_observation()


class FixedPolicyTests(unittest.TestCase):
    def test_cycles_through_the_actions(self) -> None:
        policy = FixedPolicy([Action.LEFT, Action.RIGHT], frames_per_action=1)

        decisions = [policy.decide(observe(make_snapshot())) for _ in range(4)]

        self.assertEqual(decisions, [Action.LEFT, Action.RIGHT, Action.LEFT, Action.RIGHT])

    def test_holds_each_action_for_its_frames(self) -> None:
        policy = FixedPolicy([Action.LEFT, Action.RIGHT], frames_per_action=2)

        decisions = [policy.decide(observe(make_snapshot())) for _ in range(4)]

        self.assertEqual(decisions, [Action.LEFT, Action.LEFT, Action.RIGHT, Action.RIGHT])

    def test_rejects_an_empty_pattern(self) -> None:
        with self.assertRaises(ValueError):
            FixedPolicy([])

    def test_rejects_a_non_positive_duration(self) -> None:
        with self.assertRaises(ValueError):
            FixedPolicy([Action.SHOOT], frames_per_action=0)


PLAYER = (0.0, 400.0)
"""Where the tests put the player: the middle of the field, near the bottom.

Position matters because the policy scores the spot each move reaches.
"""


class EvasivePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = EvasivePolicy()

    def decide(self, **snapshot: object) -> Action:
        return self.policy.decide(observe(make_snapshot(player=PLAYER, **snapshot)))

    def test_shoots_and_stays_focused_on_a_clear_screen(self) -> None:
        action = self.decide()

        self.assertIn(Action.SHOOT, action)
        self.assertIn(Action.FOCUS, action)
        self.assertFalse(action & (Action.LEFT | Action.RIGHT | Action.UP | Action.DOWN))

    def test_taps_shoot_every_other_frame_on_a_quiet_screen(self) -> None:
        actions = [self.decide() for _ in range(4)]

        self.assertEqual([Action.SHOOT in action for action in actions], [True, False, True, False])

    def test_keeps_shooting_when_more_than_one_enemy_is_present(self) -> None:
        enemies = (make_enemy(-50.0, 100.0), make_enemy(50.0, 100.0))

        actions = [self.decide(enemies=enemies) for _ in range(2)]

        self.assertTrue(all(Action.SHOOT in action for action in actions))

    def test_keeps_shooting_when_a_bullet_is_within_33_pixels(self) -> None:
        bullet = make_bullet(33.0, 400.0)

        actions = [self.decide(enemy_bullets=(bullet,)) for _ in range(2)]

        self.assertTrue(all(Action.SHOOT in action for action in actions))

    def test_keeps_shooting_at_a_lone_enemy_during_a_distant_volley(self) -> None:
        enemy = make_enemy(0.0, 100.0)
        bullet = make_bullet(0.0, 130.0)
        for _ in range(4):
            self.assertIn(Action.SHOOT, self.decide(enemies=(enemy,), enemy_bullets=(bullet,)))

    def test_lone_enemy_returns_to_dialogue_taps_after_a_volley(self) -> None:
        enemies = (make_enemy(0.0, 100.0),)
        self.decide(enemies=enemies, enemy_bullets=(make_bullet(0.0, 140.0),))
        self.assertNotIn(Action.SHOOT, self.decide(enemies=enemies))
        self.assertIn(Action.SHOOT, self.decide(enemies=enemies))

    def test_keeps_shooting_during_lasers(self) -> None:
        for _ in range(2):
            self.assertIn(Action.SHOOT, self.decide(enemy_lasers=(make_laser(100.0, 100.0),)))

    def test_a_bullet_beyond_33_pixels_does_not_stop_dialogue_tapping(self) -> None:
        bullet = make_bullet(33.1, 400.0)

        actions = [self.decide(enemy_bullets=(bullet,)) for _ in range(2)]

        self.assertEqual([Action.SHOOT in action for action in actions], [True, False])

    def test_confirmed_deathbomb_overrides_estimated_cooldown_only_when_available(self) -> None:
        policy = EvasivePolicy()
        view = observe(make_snapshot(power=300, player=(0, 400)))
        policy.recommend(view)  # Establish the life count before starting cooldown.
        policy.commit(Action.BOMB)
        for frames, ready, reserves, expected in ((0, True, 1, False), (1, False, 1, False),
                                                 (1, True, 0, False), (1, True, 1, True)):
            inv = replace(view.inventory, deathbomb_frames=frames, bomb_ready=ready, bomb_reserves=reserves)
            action, alternatives = policy.recommend_with_alternatives(replace(view, inventory=inv))
            self.assertEqual(bool(action & Action.BOMB), expected)
            self.assertTrue(all(bool(a & Action.BOMB) == expected for a in alternatives))

    def test_invulnerability_suppresses_predictive_bomb_but_not_rescue(self) -> None:
        view = observe(make_snapshot(power=20, player=PLAYER, enemy_bullets=(make_bullet(*PLAYER),)))
        inv = replace(view.inventory, invulnerable_frames=6, bomb_ready=True)
        policy = EvasivePolicy()
        self.assertNotIn(Action.BOMB, policy.decide(replace(view, inventory=inv)))
        rescue = replace(inv, deathbomb_frames=8)
        self.assertIn(Action.BOMB, policy.decide(replace(view, inventory=rescue)))

    def test_bombs_when_a_bullet_is_already_on_the_player(self) -> None:
        # Nothing can be reached: the bullet is hit on the very first frame.
        action = self.decide(power=20, enemy_bullets=(make_bullet(*PLAYER),))

        self.assertIn(Action.BOMB, action)

    def test_does_not_bomb_below_the_power_cost(self) -> None:
        bullets = (make_bullet(*PLAYER),)

        for power in (0, 19):
            with self.subTest(power=power):
                policy = EvasivePolicy()
                action = policy.decide(
                    observe(
                        make_snapshot(
                            player=PLAYER,
                            power=power,
                            enemy_bullets=bullets,
                        )
                    )
                )

                self.assertNotIn(Action.BOMB, action)

    def test_does_not_spend_a_second_bomb_straight_away(self) -> None:
        bullets = (make_bullet(*PLAYER),)

        self.assertIn(Action.BOMB, self.decide(power=20, enemy_bullets=bullets))
        self.assertNotIn(Action.BOMB, self.decide(power=20, enemy_bullets=bullets))

    def test_the_bomb_cooldown_lasts_the_configured_frames(self) -> None:
        policy = EvasivePolicy(bomb_cooldown_frames=5)
        observation = observe(
            make_snapshot(
                player=PLAYER,
                power=20,
                enemy_bullets=(make_bullet(*PLAYER),),
            )
        )

        self.assertIn(Action.BOMB, policy.decide(observation))
        for _ in range(5):
            self.assertNotIn(Action.BOMB, policy.decide(observation))
        self.assertIn(Action.BOMB, policy.decide(observation))

    def test_a_new_run_clears_the_bomb_cooldown(self) -> None:
        bullets = (make_bullet(*PLAYER),)

        self.assertIn(
            Action.BOMB,
            self.decide(power=20, enemy_bullets=bullets, lives=0),
        )
        # The next run hands out fresh bombs, so the old cooldown must not hold.
        self.assertIn(
            Action.BOMB,
            self.decide(power=20, enemy_bullets=bullets, lives=2),
        )

    def test_does_not_bomb_a_bullet_it_has_room_to_avoid(self) -> None:
        # The old rule bombed anything inside 24 px; here there is room to move.
        action = self.decide(enemy_bullets=(make_bullet(20.0, 400.0, dx=-3.0, dy=0.0),))

        self.assertNotIn(Action.BOMB, action)

    def test_steps_out_of_the_way_of_a_bullet_that_is_closing_in(self) -> None:
        # Closing in from the right, with a still bullet 20 px above and below:
        # the only way through is to the left.
        bullets = (
            make_bullet(30.0, 400.0, dx=-3.0, dy=0.0),
            make_bullet(0.0, 380.0, dx=0.0, dy=0.0),
            make_bullet(0.0, 420.0, dx=0.0, dy=0.0),
        )

        action = self.decide(enemy_bullets=bullets)

        self.assertIn(Action.LEFT, action)
        self.assertNotIn(Action.RIGHT, action)

    def test_steps_the_other_way_when_the_bullet_is_on_the_left(self) -> None:
        bullets = (
            make_bullet(-30.0, 400.0, dx=3.0, dy=0.0),
            make_bullet(0.0, 380.0, dx=0.0, dy=0.0),
            make_bullet(0.0, 420.0, dx=0.0, dy=0.0),
        )

        action = self.decide(enemy_bullets=bullets)

        self.assertIn(Action.RIGHT, action)
        self.assertNotIn(Action.LEFT, action)

    def test_leaves_a_bullet_that_is_flying_away_alone(self) -> None:
        # The old rule only saw a bullet 30 px away and jumped aside; this one
        # can see that it is leaving.
        action = self.decide(enemy_bullets=(make_bullet(30.0, 400.0, dx=3.0, dy=0.0),))

        self.assertNotIn(Action.BOMB, action)
        self.assertNotIn(Action.LEFT, action)

    def test_stands_still_in_the_gap_between_two_bullets(self) -> None:
        # 9 px above and below, just outside the hit box: every step is into one
        # of them, so standing still is the only way through.
        bullets = (make_bullet(0.0, 391.0, dx=0.0, dy=0.0), make_bullet(0.0, 409.0, dx=0.0, dy=0.0))

        action = self.decide(enemy_bullets=bullets)

        self.assertNotIn(Action.BOMB, action)
        self.assertFalse(action & (Action.LEFT | Action.RIGHT | Action.UP | Action.DOWN))

    def test_brakes_in_a_pocket_when_every_straight_path_fails(self) -> None:
        # A falling bullet closes the centre. The right pocket ends at x=21.5:
        # slow right runs into the wall on frame 11, fast right on frame 5,
        # but four fast steps followed by a stop fit at x=18.
        walls = tuple(
            make_bullet(x, y, dy=0.0)
            for y in (390.0, 410.0) for x in (-8.0, 8.0, 24.0)
        )
        bullets = walls + (
            make_bullet(-12.0, 400.0, dy=0.0),
            make_bullet(30.0, 400.0, dy=0.0),
            make_bullet(0.0, 372.0, dy=4.0),
        )
        action = self.decide(enemy_bullets=bullets)
        self.assertIn(Action.RIGHT, action)
        self.assertNotIn(Action.FOCUS, action)
        traced = EvasivePolicy()
        traced.trace_decisions = True
        self.assertEqual(traced.decide(observe(make_snapshot(player=PLAYER, enemy_bullets=bullets))), action)
        self.assertEqual(traced.last_decision.brake_after, 4)

    def test_replanning_can_brake_before_the_pocket_wall_without_bombing(self) -> None:
        # The only escape from the falling bullet is two fast steps right.
        # At x=9 even a focused step would hit the wall at x=19.
        walls = tuple(
            make_bullet(x, y, dy=0.0)
            for y in (390.0, 410.0) for x in (-8.0, 8.0)
        ) + (make_bullet(-10.0, 400.0, dy=0.0), make_bullet(19.0, 400.0, dy=0.0))
        for frame, x in enumerate((0.0, 4.5, 9.0)):
            falling = make_bullet(0.0, 384.0 + 4 * frame, dy=4.0)
            action = self.policy.decide(observe(make_snapshot(
                player=(x, 400.0), power=100, enemy_bullets=walls + (falling,),
            )))
            expected = Action.RIGHT if frame < 2 else Action.FOCUS
            self.assertEqual(action, expected | Action.SHOOT)

    def test_turn_between_crossing_shots_instead_of_bombing(self) -> None:
        view = observe(make_snapshot(
            player=(0, 300), power=40,
            enemy_bullets=(
                make_bullet(12, 300, size=10, dx=-4, dy=1),
                make_bullet(-12, 292, size=10, dx=3, dy=0),
            ),
        ))
        policy = EvasivePolicy(horizon=6, bomb_frames=6)
        policy.trace_decisions = True
        action, alternatives = policy.recommend_with_alternatives(view)
        self.assertEqual(action, Action.LEFT | Action.DOWN | Action.SHOOT)
        self.assertEqual(alternatives, (action,))
        self.assertTrue(policy.last_decision.turned)
        self.assertIsNone(policy.last_decision.first_hit)
        self.assertIsNone(policy.last_decision.brake_after)

    def test_powerless_corner_escape_can_graze_the_safety_buffer(self) -> None:
        # Reduced from an Extra ending. At the usual margin, walking into
        # the left wall lasts longest. A tighter walk can slip to the right.
        bullets = tuple(
            make_bullet(x, y, size=4.0, dx=-1.09, dy=1.18)
            for x, y in ((-179.83, 421.59), (-173.80, 422.35), (-167.71, 422.32), (-161.69, 421.49))
        ) + (make_bullet(-145.63, 421.77, size=4.0, dx=-1.02, dy=1.24),)
        for power, direction in ((0, Action.RIGHT), (20, Action.LEFT)):
            snapshot = make_snapshot(player=(-179.2, 428.82), power=power, enemy_bullets=bullets)
            action, alternatives = self.policy.recommend_with_alternatives(observe(snapshot))
            traced = EvasivePolicy()
            traced.trace_decisions = True
            self.assertEqual(traced.recommend_with_alternatives(observe(snapshot)), (action, alternatives))
            self.assertEqual(traced.last_decision.margin, traced.margin if power else 2.0)
            self.assertEqual(action, direction | Action.DOWN | Action.SHOOT)
            self.assertIn(action, alternatives)

        warning = replace(make_laser(0, 100), active=False)
        snapshot = make_snapshot(player=(-179.2, 428.82), enemy_bullets=bullets, enemy_lasers=(warning,))
        self.assertIn(Action.RIGHT, self.policy.recommend(observe(snapshot)))

        for hazards in (dict(enemies=(make_enemy(-179.2, 330.0),)),
                        dict(enemy_lasers=(make_laser(0.0, 100.0),))):
            snapshot = make_snapshot(player=(-179.2, 428.82), enemy_bullets=bullets, **hazards)
            self.assertIn(Action.LEFT, self.policy.recommend(observe(snapshot)))

        # A distant ring shooter is present for forecasting but not in the walk.
        ring = tuple(
            make_bullet(40 * math.cos(a), 200 + 40 * math.sin(a), dx=0, dy=1)
            for a in (math.tau * i / 32 for i in range(32))
        )
        view = observe(make_snapshot(
            player=(-179.2, 428.82), enemies=(make_enemy(0, 200),), enemy_bullets=bullets + ring,
        ))
        self.assertIsNotNone(dodging.ring_target(view, 12))
        self.assertIn(Action.RIGHT, self.policy.recommend(view))

        # Replan through this five-bullet gap, not the entire original wave.
        x, y = -179.2, 428.82
        steps = {key: (dx, dy) for key, dx, dy in dodging.moves(movement=view.movement)}
        for frame in range(12):
            snapshot = make_snapshot(player=(x, y), enemy_bullets=bullets)
            action = self.policy.decide(observe(snapshot))
            dx, dy = steps[action & ~Action.SHOOT]
            hit, x, y = dodging.survival(
                x, y, dx, dy, dodging.boxes_from(snapshot),
                horizon=1, margin=2.0, movement=snapshot.movement,
            )
            self.assertEqual(hit, 2, frame)
            bullets = tuple(replace(b, x=b.x + b.dx, y=b.y + b.dy) for b in bullets)
        self.assertLess(y, min(b.y for b in bullets) - 4.0)

    def test_ignores_a_bullet_that_cannot_arrive_in_time(self) -> None:
        action = self.decide(enemy_bullets=(make_bullet(0.0, 100.0),))

        self.assertFalse(action & (Action.LEFT | Action.RIGHT | Action.UP | Action.DOWN))

    def test_steps_aside_for_a_bullet_that_will_arrive(self) -> None:
        # Ten frames out: inside the walk, so the move that stands still is
        # dropped and the policy has to go somewhere.
        action = self.decide(enemy_bullets=(make_bullet(0.0, 380.0, dx=0.0, dy=2.0),))

        self.assertTrue(action & (Action.LEFT | Action.RIGHT | Action.UP | Action.DOWN))

    def test_new_run_does_not_inherit_a_laser_velocity(self) -> None:
        previous = make_snapshot(player=PLAYER, lives=0, enemy_lasers=(make_laser(-36.0, 400.0),))
        restart = make_snapshot(player=PLAYER, lives=2, enemy_lasers=(make_laser(-30.0, 400.0),))
        self.policy.decide(observe(previous))
        self.assertEqual(self.policy.decide(observe(restart)), EvasivePolicy().decide(observe(restart)))

    def test_lasers_are_treated_as_hazards(self) -> None:
        action = self.decide(power=20, enemy_lasers=(make_laser(*PLAYER),))

        self.assertIn(Action.BOMB, action)

    def test_aims_at_the_nearest_enemy_when_nothing_is_near(self) -> None:
        action = self.decide(enemies=(make_enemy(150.0, 100.0),))

        self.assertIn(Action.RIGHT, action)

    def test_does_not_aim_behind_the_player(self) -> None:
        behind = make_enemy(-10, 420)
        ahead = make_enemy(90, 100)
        view = observe(make_snapshot(player=(0, 260), enemies=(behind, ahead)))
        self.assertIn(Action.RIGHT, self.policy.decide(view))

    def test_prefers_a_wider_target_but_not_across_the_field(self) -> None:
        small = make_enemy(-24, 100)
        wide = make_enemy(48, 100, size=44)
        self.assertIn(Action.RIGHT, self.decide(enemies=(small, wide)))
        distant = replace(wide, x=170, width=100)
        self.assertIn(Action.RIGHT, self.decide(enemies=(small, wide, distant)))
        self.assertIn(Action.LEFT, self.decide(enemies=(small, distant)))

    def test_does_not_move_when_already_aligned_with_the_enemy(self) -> None:
        action = self.decide(enemies=(make_enemy(0.0, 100.0),))

        self.assertFalse(action & (Action.LEFT | Action.RIGHT))
        self.assertIn(Action.SHOOT, action)

    def test_streams_around_translating_rings_but_not_radial_bursts(self) -> None:
        ring = tuple(
            make_bullet(48 * math.cos(angle), 224 + 48 * math.sin(angle), dy=1.5)
            for angle in (math.tau * i / 48 for i in range(48))
        )
        field = make_snapshot(player=PLAYER, enemies=(make_enemy(0.0, 224.0),), enemy_bullets=ring)
        baseline = self.policy.recommend(observe(field))
        self.assertEqual(baseline, Action.LEFT | Action.UP | Action.FOCUS | Action.SHOOT)
        # Aimed at the usual endpoint, but it won't arrive until frame 30.
        incoming = make_bullet(-24.0, 310.0, dy=3.0)
        threatened = replace(field, enemy_bullets=ring + (incoming,))
        action = self.policy.recommend(observe(threatened))
        self.assertEqual(action, Action.LEFT | Action.SHOOT)
        distant = make_bullet(-17.0, 202.0, dy=6.0)
        outside = replace(field, enemy_bullets=ring + (distant,))
        self.assertEqual(self.policy.recommend(observe(outside)), action)
        self.assertNotIn(Action.BOMB, action)
        warning = replace(make_laser(0, 100), active=False)
        self.assertIsNotNone(dodging.ring_target(replace(field, enemy_lasers=(warning,)), 12))
        partial = replace(field, enemy_bullets=ring[:32])
        self.assertIsNone(dodging.ring_target(partial, 12))
        side = replace(field, player=Point(-160.0, 224.0))
        self.assertIn(Action.UP, self.policy.recommend(observe(side)))
        burst = tuple(replace(b, dx=b.x / 32, dy=(b.y - 224) / 32) for b in ring)
        self.assertIsNone(dodging.ring_target(replace(field, enemy_bullets=burst), 12))
        line = tuple(make_bullet(0.0, 180.0 + i, dy=1.5) for i in range(48))
        self.assertIsNone(dodging.ring_target(replace(field, enemy_bullets=line), 12))

        wall = tuple(make_bullet(-12.0, y, dy=0.0) for y in range(340, 450, 4))
        blocked = replace(field, enemy_bullets=ring + wall)
        self.assertNotIn(Action.LEFT, self.policy.recommend(observe(blocked)))

    def test_low_power_favours_nearby_drops_over_aim(self) -> None:
        enemy = make_enemy(100.0, 100.0)
        for power in (0, 19, 20, 22, 39, 40, 100):
            with self.subTest(power=power):
                action = self.decide(
                    power=power, enemies=(enemy,), enemy_bullets=(make_bullet(100.0, 120.0),),
                    resources=(Resource(-80.0, 400.0, ResourceKind.SMALL_POWER),),
                )
                self.assertIn(Action.LEFT if power < 40 else Action.RIGHT, action)
                self.assertIn(Action.SHOOT, action)

    def test_nearer_point_item_neither_gets_nor_masks_power_bonus(self) -> None:
        point = Resource(0.0, 400.0, ResourceKind.POINT).to_pickup()
        power = Resource(72.0, 400.0, ResourceKind.SMALL_POWER_ALT).to_pickup()
        baseline = dodging.resource_value(*PLAYER, (point,))
        self.assertEqual(dodging.resource_value(*PLAYER, (point,), urgency=1.0), baseline)
        for drops in ((point, power), (power, point)):
            self.assertAlmostEqual(dodging.resource_value(*PLAYER, drops, urgency=1.0), baseline + 0.25)

    def test_pickup_bonus_doubles_without_a_bomb_and_stays_local(self) -> None:
        def value(power: int, distance: float) -> float:
            item = Resource(distance, 400.0, ResourceKind.LARGE_POWER)
            snapshot = make_snapshot(power=power, resources=(item,))
            return self.policy._value(*PLAYER, observe(snapshot), (), ())

        baseline = value(40, 72.0)
        bonus = value(20, 72.0) - baseline
        self.assertGreater(bonus, 0.0)
        self.assertAlmostEqual(value(19, 72.0) - baseline, 2 * bonus)
        self.assertGreater(value(0, 143.0), value(40, 143.0))
        self.assertEqual(value(0, 144.0), value(40, 144.0))

    def test_low_power_does_not_chase_a_drop_through_a_wall(self) -> None:
        wall = tuple(make_bullet(-12.0, y) for y in range(340, 450, 4))
        item = Resource(-80.0, 400.0, ResourceKind.SMALL_POWER)
        action = self.decide(power=2, enemy_bullets=wall, resources=(item,))
        self.assertNotIn(Action.LEFT, action)

    def test_moves_towards_a_resource_point(self) -> None:
        action = self.decide(resources=(Resource(150.0, 300.0, ResourceKind.POINT),))

        self.assertIn(Action.RIGHT, action)
        self.assertIn(Action.UP, action)

    def test_focus_can_be_turned_off(self) -> None:
        action = EvasivePolicy(focus=False).decide(observe(make_snapshot(player=PLAYER)))

        self.assertNotIn(Action.FOCUS, action)

    def test_rejects_a_horizon_that_sees_nothing(self) -> None:
        with self.assertRaises(ValueError):
            EvasivePolicy(horizon=0)

    def test_rejects_a_hazard_limit_below_one(self) -> None:
        with self.assertRaises(ValueError):
            EvasivePolicy(max_hazards=0)

    def test_rejects_a_negative_bomb_cooldown(self) -> None:
        with self.assertRaises(ValueError):
            EvasivePolicy(bomb_cooldown_frames=-1)


class RandomPolicyTests(unittest.TestCase):
    def test_chooses_from_the_given_actions(self) -> None:
        policy = RandomPolicy([Action.LEFT, Action.RIGHT], seed=1)
        observation = observe(make_snapshot())

        chosen = {policy.decide(observation) for _ in range(50)}

        self.assertLessEqual(chosen, {Action.LEFT, Action.RIGHT})
        self.assertEqual(len(chosen), 2)

    def test_is_reproducible_with_a_seed(self) -> None:
        observation = observe(make_snapshot())
        first = RandomPolicy([Action.LEFT, Action.RIGHT], seed=7)
        second = RandomPolicy([Action.LEFT, Action.RIGHT], seed=7)

        self.assertEqual(
            [first.decide(observation) for _ in range(8)],
            [second.decide(observation) for _ in range(8)],
        )

    def test_rejects_an_empty_choice_list(self) -> None:
        with self.assertRaises(ValueError):
            RandomPolicy([])


class RegistryTests(unittest.TestCase):
    def test_names_the_three_policies(self) -> None:
        self.assertEqual(sorted(POLICIES), ["evasive", "fixed", "random"])

    def test_every_entry_builds_a_policy(self) -> None:
        for name, build in POLICIES.items():
            with self.subTest(policy=name):
                self.assertTrue(hasattr(build(), "decide"))


if __name__ == "__main__":
    unittest.main()
