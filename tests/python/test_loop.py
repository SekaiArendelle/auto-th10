import unittest

from unittest import mock

from auto_th10 import Action, NotInStage, Observation, Th10Env, Transition
from auto_th10 import env as env_module
from fakes import FakeSession, make_bullet, make_environment, make_snapshot, observe
from training.loop import run_episode, run_episodes
from training.policy import EvasivePolicy, FixedPolicy, RandomPolicy


def build_env(*snapshots) -> Th10Env:
    return make_environment(FakeSession(snapshots=snapshots))


class RunEpisodeTests(unittest.TestCase):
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

    def test_step_frames_keep_the_environment_delta_including_zero_terminal(self) -> None:
        for frames in (0, 7):
            with self.subTest(frames=frames):
                env = build_env(make_snapshot())
                observation = observe(make_snapshot())
                transition = Transition(
                    observation=observation,
                    action=Action.RIGHT,
                    next_observation=observe(make_snapshot(lives=-1, game_over=True)),
                    frames=frames,
                    terminated=True,
                )
                steps = []
                with (
                    mock.patch.object(env, "reset", return_value=observation),
                    mock.patch.object(env, "step", return_value=transition),
                ):
                    run_episode(env, FixedPolicy(), on_step=steps.append)
                self.assertEqual(steps[0].frames, frames)
                self.assertEqual(steps[0].action, Action.RIGHT)

    def test_stops_at_the_step_limit(self) -> None:
        env = build_env(make_snapshot(), make_snapshot(score=1), make_snapshot(score=2))

        result = run_episode(env, FixedPolicy(), max_steps=2)

        self.assertEqual(result.ending, "step_limit")
        self.assertEqual(result.steps, 2)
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

    def test_reset_hook_runs_after_reset_and_before_the_first_decision(self) -> None:
        observation = observe(make_snapshot())
        events = []
        env = mock.Mock(frames=0)
        env.reset.side_effect = lambda: events.append("reset") or observation
        env.step.return_value = Transition(
            observation=observation, action=Action.RIGHT,
            next_observation=observe(make_snapshot(lives=-1, game_over=True)),
            frames=1, terminated=True,
        )
        policy = mock.Mock(spec=["decide"])

        def decide(current: Observation) -> Action:
            self.assertIs(current, observation)
            self.assertEqual(events, ["reset", "hook"])
            events.append("decide")
            return Action.RIGHT

        policy.decide.side_effect = decide
        hook = mock.Mock(side_effect=lambda: events.append("hook"))

        result = run_episode(env, policy, on_reset=hook)

        self.assertEqual(events, ["reset", "hook", "decide"])
        self.assertEqual(result.ending, "game_over")
        hook.assert_called_once_with()
        env.step.assert_called_once_with(Action.RIGHT)

    def test_refused_reset_preserves_policy_history_and_the_resumable_pause(self) -> None:
        snapshot = make_snapshot(
            player=(0.0, 400.0), power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        env = build_env(snapshot)
        policy = EvasivePolicy()
        self.assertIn(Action.BOMB, policy.decide(observe(snapshot)))
        hook = mock.Mock(wraps=policy.reset)
        with (
            mock.patch.object(env_module, "PAUSE_SAMPLE_SECONDS", 0.0),
            mock.patch("auto_th10.restart.TAP_SECONDS", 0.0),
        ):
            env.reset()
            env.pause()
            with (
                mock.patch.object(env, "stop", wraps=env.stop) as stop,
                mock.patch.object(policy, "decide", wraps=policy.decide) as decide,
                self.assertRaisesRegex(NotInStage, "call resume"),
            ):
                run_episode(env, policy, on_reset=hook)
            hook.assert_not_called()
            decide.assert_not_called()
            stop.assert_not_called()
            resumed = env.resume()
            self.assertEqual(env.step(Action.NONE).observation, resumed)
        self.assertNotIn(Action.BOMB, policy.recommend(resumed))
        self.assertNotIn(Action.SHOOT, policy.recommend(observe(make_snapshot())))

    def test_reset_hook_failure_stops_the_started_episode(self) -> None:
        env = build_env(make_snapshot())
        policy = mock.Mock(spec=["decide"])
        failure = RuntimeError("reset hook failed")
        hook = mock.Mock(side_effect=failure)
        with (
            mock.patch.object(env, "stop", wraps=env.stop) as stop,
            self.assertRaises(RuntimeError) as raised,
        ):
            run_episode(env, policy, on_reset=hook)

        self.assertIs(raised.exception, failure)
        hook.assert_called_once_with()
        policy.decide.assert_not_called()
        stop.assert_called_once_with()
        self.assertEqual(env.session.inputs[-1], Action.NONE)
        with self.assertRaisesRegex(NotInStage, "call reset"):
            env.step(Action.NONE)

    def test_cleanup_failure_preserves_the_original_reset_hook_error(self) -> None:
        env = mock.Mock(frames=0)
        env.reset.return_value = observe(make_snapshot())
        env.stop.side_effect = OSError("release failed")
        policy = mock.Mock(spec=["decide"])
        failure = RuntimeError("reset hook failed")
        with self.assertRaises(RuntimeError) as raised:
            run_episode(env, policy, on_reset=mock.Mock(side_effect=failure))

        self.assertIs(raised.exception, failure)
        env.stop.assert_called_once_with()
        env.step.assert_not_called()
        policy.decide.assert_not_called()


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

    def test_rejects_hooked_multiple_capped_episodes_before_the_first_reset(self) -> None:
        for limit in (1, 3600):
            with self.subTest(max_steps=limit):
                env = mock.Mock()
                policy = mock.Mock(spec=["decide"])
                hook = mock.Mock()
                with self.assertRaisesRegex(ValueError, "single episode"):
                    run_episodes(env, policy, 2, max_steps=limit, on_reset=hook)
                env.reset.assert_not_called()
                env.stop.assert_not_called()
                hook.assert_not_called()
                policy.decide.assert_not_called()

    def test_forwards_reset_hook_for_each_successful_uncapped_episode(self) -> None:
        dangerous = make_snapshot(
            player=(0.0, 400.0), power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        terminal = make_snapshot(lives=-1, game_over=True)
        env = build_env(dangerous, terminal, dangerous, terminal)
        policy = EvasivePolicy()
        policy.decide(observe(dangerous))
        steps = []

        results = run_episodes(
            env, policy, 2, max_steps=None, on_reset=policy.reset,
            on_step=steps.append,
        )

        self.assertEqual([result.ending for result in results], ["game_over"] * 2)
        self.assertTrue(all(step.action & Action.BOMB for step in steps))

    def test_no_hook_keeps_decide_only_fixed_and_random_capped_segments_compatible(self) -> None:
        class DecideOnlyPolicy:
            def decide(self, observation: Observation) -> Action:
                return Action.LEFT

        snapshot = make_snapshot()
        for factory in (
            DecideOnlyPolicy,
            lambda: FixedPolicy((Action.LEFT, Action.RIGHT, Action.UP), frames_per_action=1),
            lambda: RandomPolicy(seed=31),
        ):
            with self.subTest(factory=factory):
                baseline = factory()
                expected = [baseline.decide(observe(snapshot)) for _ in range(4)]
                env = build_env(snapshot)
                steps = []

                results = run_episodes(
                    env, factory(), 4, max_steps=1, on_step=steps.append,
                )

                self.assertEqual([step.action for step in steps], expected)
                self.assertEqual([result.ending for result in results], ["step_limit"] * 4)

    def test_no_hook_keeps_evasive_cooldown_across_capped_segments(self) -> None:
        snapshot = make_snapshot(
            player=(0.0, 400.0), power=20,
            enemy_bullets=(make_bullet(0.0, 400.0),),
        )
        env = build_env(snapshot)
        policy = EvasivePolicy()
        steps = []

        run_episodes(env, policy, 2, max_steps=1, on_step=steps.append)

        self.assertEqual([bool(step.action & Action.BOMB) for step in steps], [True, False])

    def test_no_hook_does_not_call_an_available_policy_reset(self) -> None:
        env = build_env(make_snapshot())
        policy = mock.Mock(spec=["decide", "reset"])
        policy.decide.return_value = Action.LEFT
        policy.reset.side_effect = AssertionError("reset was not registered")

        run_episodes(env, policy, 2, max_steps=1)

        policy.reset.assert_not_called()
        self.assertEqual(policy.decide.call_count, 2)

    def test_rejects_a_non_positive_episode_count(self) -> None:
        with self.assertRaises(ValueError):
            run_episodes(build_env(make_snapshot()), FixedPolicy(), 0)


if __name__ == "__main__":
    unittest.main()
