"""Read TH11 or hold a gameplay action for a bounded number of decisions."""

import argparse

from auto_th import Action
from . import Th11Env, _native, snapshot, status


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("snapshot")
    hold = commands.add_parser("hold")
    hold.add_argument("steps", type=int)
    hold.add_argument("keys", nargs="+", choices=[a.name.lower() for a in Action if a != Action.ESCAPE])
    args = parser.parse_args()
    if args.command == "snapshot":
        session = _native.Session()
        try:
            print(status(session), snapshot(session))
        finally:
            session.close()
        return
    if not 1 <= args.steps <= 600:
        parser.error("hold requires 1..600 steps")
    action = Action.NONE
    for key in args.keys:
        action |= Action[key.upper()]
    with Th11Env() as env:
        first = env.reset()
        for _ in range(args.steps):
            transition = env.step(action)
            if transition.terminated:
                break
        last = transition.next_observation
        print(first.clock, first.view.player, "->", last.clock, last.view.player)


if __name__ == "__main__":
    main()
