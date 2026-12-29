"""The agent loop: observe, decide, act, record.

The loop knows neither which policy it is running nor where the observations go.
It walks an environment and hands each step to the callbacks it was given, which
is what lets the same loop collect a dataset, score a policy, or follow a
scripted player.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from auto_th import Action, Frame, GameEnv, Observation, Transition

from .policy import Policy


@dataclass(frozen=True, slots=True)
class Step[F: Frame]:
    """One transition, from the observation used to decide through its result."""

    episode: int
    index: int
    frames: int
    requested: Action
    observation: F
    action: Action
    reward: float
    next_observation: F
    terminated: bool
    decision_seconds: float | None = None
    transition_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """How one episode went."""

    episode: int
    steps: int
    frames: int
    """How many game frames the episode covered, as counted by the environment."""
    score: int
    total_reward: float
    ending: str
    """Episode outcome: 'clear', 'game_over', or 'step_limit'."""


type StepHook[F: Frame] = Callable[[Step[F]], None]
EpisodeHook = Callable[[EpisodeResult], None]
type RewardFn[T: Transition] = Callable[[T], float]


def score_delta[F: Frame](transition: Transition[F]) -> float:
    """Reward a transition by the score gained across it."""
    return float(transition.next_observation.score - transition.observation.score)


@runtime_checkable
class _TimedPolicy(Protocol):
    """Delay committing movement history until the stage clock is known."""

    def recommend(self, observation: Observation) -> Action: ...

    def commit(self, action: Action, *, frames: int) -> None: ...


@runtime_checkable
class _ObservedPolicy(Protocol):
    """Consume post-input evidence without making another recommendation."""

    def observe_result(self, observation: Observation, *, terminated: bool = False) -> None: ...


def run_episode[F: Frame, T: Transition](
    env: GameEnv[F, T],
    policy: Policy,
    *,
    episode: int = 0,
    max_steps: int | None = 3600,
    reward_fn: RewardFn[T] = score_delta,
    on_step: StepHook[F] | None = None,
) -> EpisodeResult:
    """Plays one episode: reset, then step until the run ends or the cap is hit.

    `max_steps` is a guard, not a limit anybody should reach: one minute of play
    at 60 frames is 3600 decisions. `None` drops the guard and runs until the
    run ends on its own.
    """
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    observation = env.reset()
    first_frame = env.frames
    total_reward = 0.0
    terminated = False
    ending = "step_limit"
    steps = 0
    timed = policy if isinstance(policy, _TimedPolicy) else None
    choose = timed.recommend if timed is not None else policy.decide
    observed = policy if isinstance(policy, _ObservedPolicy) else None

    try:
        view = observation.to_observation()
        while max_steps is None or steps < max_steps:
            steps += 1
            started = time.perf_counter() if on_step is not None else 0.0
            action = choose(view)
            decided = time.perf_counter() if on_step is not None else 0.0
            transition = env.step(action)
            completed = time.perf_counter() if on_step is not None else 0.0
            if timed is not None:
                timed.commit(transition.action, frames=transition.frames)
            observation = transition.next_observation
            view = observation.to_observation()
            if observed is not None:
                observed.observe_result(view, terminated=transition.terminated)
            reward = reward_fn(transition)
            terminated = transition.terminated
            total_reward += reward
            if on_step is not None:
                on_step(
                    Step(
                        episode=episode,
                        index=steps - 1,
                        frames=transition.frames,
                        requested=action,
                        observation=transition.observation,
                        action=transition.action,
                        reward=reward,
                        next_observation=observation,
                        terminated=terminated,
                        decision_seconds=decided - started,
                        transition_seconds=completed - decided,
                    )
                )
            if terminated:
                ending = "clear" if transition.cleared else "game_over"
                break
    except BaseException:
        try:
            env.stop()
        except BaseException:
            # Preserve the policy, transition, reward or hook failure that made
            # the runner unwind; the environment is already non-running.
            pass
        raise
    if not terminated:
        env.stop()

    return EpisodeResult(
        episode=episode,
        steps=steps,
        frames=env.frames - first_frame,
        score=observation.score,
        total_reward=total_reward,
        ending=ending,
    )


def run_episodes[F: Frame, T: Transition](
    env: GameEnv[F, T],
    policy: Policy,
    episodes: int,
    *,
    max_steps: int | None = 3600,
    reward_fn: RewardFn[T] = score_delta,
    on_step: StepHook[F] | None = None,
    on_episode: EpisodeHook | None = None,
) -> list[EpisodeResult]:
    """Runs `episodes` episodes back to back and returns what each one did.

    What happens between the episodes is the environment's business: with
    OnDeath.STOP the next reset() refuses a finished run, and with OnDeath.RESTART
    it drives the game back into a stage.
    """
    if episodes < 1:
        raise ValueError("episodes must be positive")
    results = []
    for episode in range(episodes):
        result = run_episode(
            env,
            policy,
            episode=episode,
            max_steps=max_steps,
            reward_fn=reward_fn,
            on_step=on_step,
        )
        results.append(result)
        if on_episode is not None:
            on_episode(result)
    return results
