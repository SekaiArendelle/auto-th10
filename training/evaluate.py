"""Plays episodes without a model and reports how they went.

This is the check that the whole loop works against a real game: the policy it
runs is a script, so a score here belongs to the pipeline rather than to a model.
Start the game, enter a stage by hand, and run it.
"""

import argparse
import json
import statistics
from contextlib import ExitStack
from pathlib import Path

from . import games
from .loop import EpisodeResult, run_episodes
from .policy import POLICIES, EvasivePolicy
from .trace import PlayTrace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.evaluate",
        description="Run scripted episodes against a game that is already in a stage.",
    )
    games.add_game_argument(parser)
    parser.add_argument("--policy", choices=sorted(POLICIES), default="evasive")
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="how many runs to play; more than one restarts after each ending",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="decisions per episode; unlimited when omitted",
    )
    parser.add_argument("--trace", type=Path, help="write a new scripted play diagnostic JSONL file")
    parser.add_argument(
        "--trace-snapshots", type=int, metavar="CONTEXT",
        help="include complete projected observations around critical events (0-120 decisions); requires --trace",
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object per line")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        games.validate_episodes(args.game, args.episodes)
    except ValueError as error:
        parser.error(str(error))
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.trace_snapshots is not None:
        if args.trace is None or not 0 <= args.trace_snapshots <= 120:
            parser.error("--trace-snapshots requires --trace and context between 0 and 120")
    # TH11 exposes the rescue window; wait for confirmation instead of
    # spending power on conservative collision predictions. TH10 doesn't.
    if args.game == "th11" and args.policy == "evasive":
        policy = EvasivePolicy(bomb_frames=0)
    elif args.game == "th10" and args.policy == "evasive":
        policy = EvasivePolicy(confirm_power_bombs=True)
    else:
        policy = POLICIES[args.policy]()
    results: list[EpisodeResult] = []

    with ExitStack() as stack:
        trace = None
        if args.trace is not None:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.trace.open("x", encoding="utf-8"))
            if isinstance(policy, EvasivePolicy):
                policy.trace_decisions = True
            trace = PlayTrace(stream, args.game, policy, snapshot_context=args.trace_snapshots)

        def finish(result: EpisodeResult) -> None:
            results.append(result)
            if trace is not None:
                trace.finish(result)

        env = stack.enter_context(games.make_environment(args.game, args.episodes))
        run_episodes(
            env,
            policy,
            args.episodes,
            max_steps=args.max_steps,
            on_step=trace.record if trace else None,
            on_episode=finish,
        )

    report(results, as_json=args.json)
    return 0


def report(results: list[EpisodeResult], *, as_json: bool) -> None:
    for result in results:
        if as_json:
            print(json.dumps(to_dict(result), sort_keys=True))
        else:
            print(
                f"episode {result.episode}: score {result.score}, {result.steps} steps, "
                f"{result.frames} frames, reward {result.total_reward:.0f}, {result.ending}"
            )
    if not results:
        return
    scores = [result.score for result in results]
    summary = {"episodes": len(results), "best": max(scores), "mean": statistics.fmean(scores)}
    if as_json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(f"{summary['episodes']} episode(s): best {summary['best']}, mean {summary['mean']:.1f}")


def to_dict(result: EpisodeResult) -> dict[str, object]:
    return {
        "episode": result.episode,
        "steps": result.steps,
        "frames": result.frames,
        "score": result.score,
        "reward": result.total_reward,
        "ending": result.ending,
    }


if __name__ == "__main__":
    raise SystemExit(main())
