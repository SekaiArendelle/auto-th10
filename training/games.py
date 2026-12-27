"""Select the live backend before opening a session or creating a recording."""

import argparse

from auto_th10 import Settings, Th10Env
from auto_th11 import Th11Env


def add_game_argument(parser: argparse.ArgumentParser, *, recording: bool = False) -> None:
    games = ("th10",) if recording else ("th10", "th11")
    parser.add_argument("--game", choices=games, default="th10", help="game to play (default: th10)")


def make_environment(game: str, episodes: int) -> Th10Env | Th11Env:
    if game == "th10":
        return Th10Env(settings=Settings.for_episodes(episodes))
    if game == "th11":
        if episodes != 1:
            raise ValueError("TH11 supports one manually started episode")
        return Th11Env()
    raise ValueError(f"unsupported game: {game}")
