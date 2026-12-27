"""Run the scripted loop with no native session, TH10 fields or raw item IDs."""

import unittest
from dataclasses import dataclass

from auto_th import Action, EnemyBullet, Inventory, Movement, Observation, Point, Transition
from training.loop import Step, run_episode
from training.policy import EvasivePolicy


@dataclass(frozen=True, slots=True)
class TestFrame:
    score: int
    bombs: int

    def to_observation(self) -> Observation:
        return Observation(
            player=Point(0, 300), inventory=Inventory(2, 0, 4, self.bombs), score=self.score,
            enemies=(), enemy_bullets=(EnemyBullet(0, 300, 20, 20, 0, 0),),
            enemy_lasers=(), pickups=(),
            movement=Movement(normal_speed=6, focus_speed=1, x_limit=184, top=32, bottom=432),
        )


class SingleStepEnv:
    def __init__(self) -> None:
        self.frames = 0
        self.start = TestFrame(12, 1)

    def reset(self) -> TestFrame:
        return self.start

    def step(self, action: Action) -> Transition[TestFrame]:
        self.frames += 3
        return Transition(self.start, action, TestFrame(27, 0), 3, True)

    def stop(self) -> None:
        raise AssertionError("the episode already ended")


class GameLoopTests(unittest.TestCase):
    def test_policy_sees_projection_but_hook_keeps_backend_frame(self) -> None:
        env = SingleStepEnv()
        steps: list[Step[TestFrame]] = []
        result = run_episode(env, EvasivePolicy(), on_step=steps.append)
        self.assertEqual((result.score, result.total_reward, result.frames), (27, 15.0, 3))
        step, = steps
        self.assertIs(step.observation, env.start)
        self.assertEqual(step.next_observation.bombs, 0)
        self.assertIn(Action.BOMB, step.action)
