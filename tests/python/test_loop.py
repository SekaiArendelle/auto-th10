import unittest
from unittest.mock import patch

from auto_th import Observation
from auto_th10 import Action, NotInStage, Th10Env, Transition
from fakes import FakeSession, make_bullet, make_environment, make_snapshot
from training.loop import run_episode, run_episodes
from training.policy import EvasivePolicy, FixedPolicy


def build_env(*snapshots) -> Th10Env:
    return make_environment(FakeSession(snapshots=snapshots))


class RunEpisodeTests(unittest.TestCase):
    def test_reward_can_require_the_concrete_backend_transition(self) -> None:
        def power_delta(transition: Transition) -> float:
            self.assertIsInstance(transition, Transition)
            return float(transition.next_observation.snapshot.power - transition.observation.snapshot.power)

        env = build_env(make_snapshot(power=21), make_snapshot(power=1))
        result = run_episode(env, FixedPolicy(), max_steps=1, reward_fn=power_delta)
        self.assertEqual(result.total_reward, -20.0)

    def test_story_clear_from_a_manually_entered_stage(self) -> None:
        session = FakeSession(snapshots=(make_snapshot(score=5), make_snapshot(score=123, cleared=True)))
        env = make_environment(session)
        result = run_episode(env, FixedPolicy([Action.SHOOT]))
        self.assertEqual(result.ending, "clear")
        self.assertEqual(result.score, 123)
        self.assertEqual(session.inputs[-1], Action.NONE)
        with self.assertRaises(NotInStage):
            env.step(Action.LEFT)

    def test_runs_until_the_run_is_over(self) -> None:
        env = build_env(
            make_snapshot(score=0),
            make_snapshot(score=5),
            make_snapshot(score=9, lives=-1, game_over=True),
        )
        steps = []

        result = run_episode(
            env,
            FixedPolicy([Action.SHOOT], frames_per_action=1),
            on_step=steps.append,
        )

        self.assertEqual(result.ending, "game_over")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.score, 9)
        self.assertEqual(result.total_reward, 9.0)
        self.assertEqual([step.action for step in steps], [Action.SHOOT, Action.SHOOT])
        self.assertEqual([step.index for step in steps], [0, 1])
        self.assertTrue(steps[-1].terminated)

    def test_stops_at_the_step_limit(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(score=1), make_snapshot(score=2))

        result = run_episode(env, FixedPolicy(), max_steps=2)

        self.assertEqual(result.ending, "step_limit")
        self.assertEqual(result.steps, 2)
        self.assertEqual(env.session.inputs[-1], Action.NONE)

    def test_commits_elapsed_frames_once_for_scripted_play(self) -> None:
        env = make_environment(FakeSession(snapshots=[make_snapshot()] * 2, frame_step=3))
        policy = EvasivePolicy()
        steps = []
        with patch.object(policy, "commit", wraps=policy.commit) as commit:
            result = run_episode(env, policy, max_steps=1, on_step=steps.append)
        self.assertEqual(result.frames, 3)
        commit.assert_called_once_with(steps[0].action, frames=3)

    def test_bomb_confirmation_is_observed_before_trace_hook(self) -> None:
        initial = make_snapshot(power=80, player=(0, 400))
        env = build_env(initial, make_snapshot(power=60, player=(0, 400)))
        policy = EvasivePolicy(confirm_power_bombs=True)
        statuses = []
        # Force a submitted bomb without depending on the escape search fixture.
        recommend = policy.recommend

        def bomb(view: Observation) -> Action:
            recommend(view)
            return Action.BOMB

        with patch.object(policy, "recommend", side_effect=bomb):
            result = run_episode(
                env, policy, max_steps=1,
                on_step=lambda step: statuses.append((step, policy.bomb_status)),
            )
        step, status = statuses[0]
        self.assertEqual(status.state, "confirmed")
        self.assertIn("bomb_confirmed", status.events)
        self.assertIsNotNone(step.decision_seconds)
        self.assertGreaterEqual(step.decision_seconds, 0)
        self.assertGreaterEqual(step.transition_seconds, 0)
        self.assertEqual(result.ending, "step_limit")
        self.assertEqual(env.session.inputs[-1], Action.NONE)

    def test_new_life_between_episodes_does_not_inherit_delivery_cooldown(self) -> None:
        danger = {"player": (0, 400), "enemy_bullets": (make_bullet(0, 400),)}
        env = build_env(
            make_snapshot(power=80, **danger), make_snapshot(power=60, **danger),
            make_snapshot(power=80, lives=3, **danger), make_snapshot(power=80, lives=3, **danger),
        )
        policy = EvasivePolicy(confirm_power_bombs=True)
        run_episode(env, policy, max_steps=1)
        self.assertEqual(policy.bomb_status.state, "confirmed")
        actions = []
        run_episode(env, policy, max_steps=1, on_step=lambda step: actions.append(step.requested))
        self.assertTrue(actions[0] & Action.BOMB)
        self.assertEqual(policy.bomb_status.state, "press")
        self.assertEqual(env.session.inputs[-1], Action.NONE)

    def test_result_observation_failure_releases_input(self) -> None:
        env = build_env(make_snapshot(), make_snapshot())
        policy = EvasivePolicy(confirm_power_bombs=True)
        with patch.object(policy, "observe_result", side_effect=[None, ValueError("bad evidence")]):
            with self.assertRaisesRegex(ValueError, "bad evidence"):
                run_episode(env, policy, max_steps=1)
        self.assertEqual(env.session.inputs[-1], Action.NONE)

    def test_counts_the_frames_the_episode_covered(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(), make_snapshot(lives=-1, game_over=True))

        result = run_episode(env, FixedPolicy(), max_steps=5)

        self.assertEqual(result.frames, result.steps)

    def test_without_a_step_limit_it_runs_until_the_run_is_over(self) -> None:
        env = build_env(
            make_snapshot(),
            make_snapshot(score=1),
            make_snapshot(lives=-1, game_over=True),
        )

        result = run_episode(env, FixedPolicy(), max_steps=None)

        self.assertEqual(result.ending, "game_over")
        self.assertEqual(result.steps, 2)

    def test_ending_on_the_final_allowed_step_is_a_game_over(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(lives=-1, game_over=True))

        result = run_episode(env, FixedPolicy(), max_steps=1)

        self.assertEqual(result.ending, "game_over")
        self.assertEqual(result.steps, 1)

    def test_rejects_a_non_positive_step_limit(self) -> None:
        with self.assertRaises(ValueError):
            run_episode(build_env(make_snapshot()), FixedPolicy(), max_steps=0)

    def test_the_step_hook_can_be_left_out(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(lives=-1, game_over=True))

        result = run_episode(env, FixedPolicy())

        self.assertEqual(result.steps, 1)

    def test_a_step_keeps_the_observation_used_to_choose_its_action(self) -> None:
        env = build_env(make_snapshot(score=10), make_snapshot(score=25, game_over=True))
        steps = []

        run_episode(env, FixedPolicy(), on_step=steps.append)

        self.assertEqual(steps[0].observation.snapshot.score, 10)
        self.assertEqual(steps[0].next_observation.snapshot.score, 25)
        self.assertEqual(steps[0].reward, 15.0)

    def test_the_runner_owns_reward_calculation(self) -> None:
        env = build_env(make_snapshot(score=10), make_snapshot(score=25, game_over=True))

        result = run_episode(env, FixedPolicy(), reward_fn=lambda transition: -1.0)

        self.assertEqual(result.total_reward, -1.0)

    def test_a_reward_failure_releases_the_applied_action(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(score=1))

        with self.assertRaises(ZeroDivisionError):
            run_episode(
                env,
                FixedPolicy(),
                reward_fn=lambda transition: 1 / 0,
            )

        self.assertEqual(env.session.inputs[-1], Action.NONE)

    def test_a_release_failure_does_not_hide_the_reward_error(self) -> None:
        class BrokenReleaseSession(FakeSession):
            def set_input(self, action: object) -> None:
                if int(action) == int(Action.NONE):
                    raise OSError("release failed")
                super().set_input(action)

        env = make_environment(BrokenReleaseSession(
                snapshots=(make_snapshot(), make_snapshot(score=1))
            ))

        with self.assertRaises(ZeroDivisionError):
            run_episode(
                env,
                FixedPolicy(),
                reward_fn=lambda transition: 1 / 0,
            )


class RunEpisodesTests(unittest.TestCase):
    def test_numbers_the_episodes_and_reports_each_one(self) -> None:
        env = build_env(
            make_snapshot(),
            make_snapshot(lives=-1, game_over=True),
            make_snapshot(),
            make_snapshot(lives=-1, game_over=True),
        )
        seen = []

        results = run_episodes(env, FixedPolicy(), 2, on_episode=seen.append)

        self.assertEqual([result.episode for result in results], [0, 1])
        self.assertEqual(seen, results)
        self.assertEqual([result.steps for result in results], [1, 1])

    def test_rejects_a_non_positive_episode_count(self) -> None:
        with self.assertRaises(ValueError):
            run_episodes(build_env(make_snapshot()), FixedPolicy(), 0)


if __name__ == "__main__":
    unittest.main()
