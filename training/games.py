"""Select the live backend before opening a session or creating a recording."""

import argparse

from auto_th10 import Settings, Th10Env
from auto_th11 import Th11Env


def add_game_argument(parser: argparse.ArgumentParser, *, th10_only: bool = False) -> None:
    games = ("th10",) if th10_only else ("th10", "th11")
    parser.add_argument("--game", choices=games, required=True, help="game to run")


def validate_episodes(game: str, episodes: int) -> None:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if game == "th11" and episodes != 1:
        raise ValueError("TH11 supports one manually started episode")


def make_environment(game: str, episodes: int) -> Th10Env | Th11Env:
    validate_episodes(game, episodes)
    if game == "th10":
        return Th10Env(settings=Settings.for_episodes(episodes))
    if game == "th11":
        return Th11Env()
    raise ValueError(f"unsupported game: {game}")
