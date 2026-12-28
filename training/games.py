"""Select the live backend before opening a session or creating a recording."""

import argparse

from auto_th10 import Settings, Th10Env
from auto_th11 import Th11Env
from auto_th15 import Th15Env


def add_game_argument(parser: argparse.ArgumentParser, *, th10_only: bool = False) -> None:
    games = ("th10",) if th10_only else ("th10", "th11", "th15")
    parser.add_argument("--game", choices=games, required=True, help="game to run")


def validate_episodes(game: str, episodes: int) -> None:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if game in ("th11", "th15") and episodes != 1:
        raise ValueError(f"{game.upper()} supports one manually started episode")


def make_environment(game: str, episodes: int) -> Th10Env | Th11Env | Th15Env:
    validate_episodes(game, episodes)
    if game == "th10":
        return Th10Env(settings=Settings.for_episodes(episodes))
    if game == "th11":
        return Th11Env()
    if game == "th15":
        return Th15Env()
    raise ValueError(f"unsupported game: {game}")
