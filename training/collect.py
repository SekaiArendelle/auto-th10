"""Record scripted memory trajectories with unchanged schema-2 transition rows.

By default, data/trajectories/<timestamp>-<policy>/ is an exclusive dataset package
with a manifest and compressed records. --dataset chooses another directory;
--out retains exclusive bare JSONL output. Producer metadata identifies a script,
without claiming its decisions are verified expert labels.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import inspect
import json
import pathlib
import time

from auto_th10 import Settings, Th10Env

from . import dataset
from .collection import EvasiveCollectionPolicy, TEACHER_SEMANTICS_VERSION
from .loop import Step, run_episodes
from .policy import POLICIES

DEFAULT_DIRECTORY = pathlib.Path("data/trajectories")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.collect",
        description="Record a scripted policy's trajectory against a running game.",
    )
    parser.add_argument("--policy", choices=sorted(POLICIES), default="evasive")
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="how many runs to record; more than one restarts after each ending",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="optional decisions per episode; by default record the complete run",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--dataset", type=pathlib.Path, default=None, metavar="DIR",
        help="new dataset directory; defaults to data/trajectories/<timestamp>-<policy>/",
    )
    output.add_argument(
        "--out", type=pathlib.Path, default=None, metavar="FILE",
        help="write an exclusive bare schema-2 JSONL file instead of a package",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.max_steps is not None and args.episodes > 1:
        parser.error(
            "--max-steps requires a single episode; a capped run cannot be "
            "restarted as an independent trajectory"
        )
    output = args.out or args.dataset or (
        DEFAULT_DIRECTORY / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.policy}"
    )
    policy = POLICIES[args.policy]()
    if args.policy == "evasive":
        policy = EvasiveCollectionPolicy(policy)
    settings = Settings.for_episodes(args.episodes)
    written = 0

    with ExitStack() as stack:
        if args.out is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(output.open("x", encoding="utf-8"))

            def write_row(row: dict[str, object]) -> None:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        else:
            from .trajectories import DatasetWriter

            writer = stack.enter_context(DatasetWriter(
                output, kind="memory", producer={"kind": "script", "name": args.policy},
                metadata=_collection_metadata(args, policy),
            ))
            write_row = writer.write
        env = stack.enter_context(Th10Env(settings=settings))

        def record(step: Step) -> None:
            nonlocal written
            if isinstance(policy, EvasiveCollectionPolicy):
                policy.feedback(step)
            write_row(dataset.to_row(step))
            written += 1

        results = run_episodes(
            env, policy, args.episodes, max_steps=args.max_steps, on_step=record,
            on_episode=policy.on_episode if isinstance(policy, EvasiveCollectionPolicy) else None,
        )

    incomplete = [result.episode for result in results if result.ending != "game_over"]
    print(f"wrote {written} step(s) to {output}")
    if incomplete:
        print(f"incomplete episode(s): {incomplete} (collection step limit reached)")
    return 0


def _collection_metadata(args: argparse.Namespace, policy: object) -> dict[str, object]:
    underlying = policy.teacher.policy if isinstance(policy, EvasiveCollectionPolicy) else policy
    parameters = {
        name: getattr(underlying, name, parameter.default)
        for name, parameter in inspect.signature(type(underlying)).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    sources = ("collect.py", "dataset.py", "loop.py", "policy.py", "dodging.py", "shooting.py")
    metadata: dict[str, object] = {
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "policy_parameters": parameters,
    }
    if isinstance(policy, EvasiveCollectionPolicy):
        metadata.update({
            "teacher": {
                "name": "EvasiveTeacher",
                "semantics_version": TEACHER_SEMANTICS_VERSION,
            },
            "feature_spec": asdict(policy.teacher.feature_spec),
        })
        sources += ("collection.py", "rl/teacher.py", "rl/features.py", "rl/actions.py")
    digest = hashlib.sha256()
    fingerprints = {}
    root = pathlib.Path(__file__).resolve().parent
    for name in sources:
        source = (root / name).read_bytes()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(source + b"\0")
        fingerprints[name] = hashlib.sha256(source).hexdigest()
    metadata["source_sha256"] = digest.hexdigest()
    if isinstance(policy, EvasiveCollectionPolicy):
        metadata["source_files_sha256"] = fingerprints
    return metadata


if __name__ == "__main__":
    raise SystemExit(main())
