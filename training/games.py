"""Select the live backend before opening a session or creating a recording."""

import argparse

from auto_th10 import Settings, Th10Env


def add_game_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--game", choices=("th10",), default="th10", help="game to play (default: th10)")


def make_environment(game: str, episodes: int) -> Th10Env:
    if game == "th10":
        return Th10Env(settings=Settings.for_episodes(episodes))
    raise ValueError(f"unsupported game: {game}")
