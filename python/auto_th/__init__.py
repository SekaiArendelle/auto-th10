"""Game-independent inputs and logical playfield observations for scripted policies."""

from dataclasses import dataclass
from enum import IntFlag, auto

__all__ = [
    "Action", "DEFAULT_MOVEMENT", "EnemyBullet", "EnemyLaser", "Inventory", "Movement",
    "Observation", "Pickup", "PickupEffect", "Point", "Rect",
]


class Action(IntFlag):
    NONE = 0
    LEFT = 1 << 0
    RIGHT = 1 << 1
    UP = 1 << 2
    DOWN = 1 << 3
    SHOOT = 1 << 4
    FOCUS = 1 << 5
    BOMB = 1 << 6
    ESCAPE = 1 << 7


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Rect:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class EnemyBullet(Rect):
    dx: float
    dy: float


@dataclass(frozen=True, slots=True)
class EnemyLaser(Rect):
    radian: float


class PickupEffect(IntFlag):
    """Potential gains, not current utility. A single pickup may supply several."""

    NONE = 0
    POWER = auto()
    LIFE = auto()
    SCORE = auto()
    SPECIAL = auto()
    BOMB_RESERVE = auto()


@dataclass(frozen=True, slots=True)
class Pickup(Point):
    effects: PickupEffect

    @property
    def replenishes_bomb_reserve(self) -> bool:
        return bool(self.effects & PickupEffect.BOMB_RESERVE)


@dataclass(frozen=True, slots=True)
class Inventory:
    lives: int
    power: float
    max_power: float
    bomb_reserves: int
    # None means that only affordability is observed, not the game's input gate.
    bomb_ready: bool | None = None

    @property
    def can_request_bomb(self) -> bool:
        return self.bomb_reserves > 0 and self.bomb_ready is not False


@dataclass(frozen=True, slots=True)
class Movement:
    """Logical pixels per game frame and limits for the player's centre.

    Defaults preserve the original TH10 movement model. X is centred, Y grows down.
    """

    normal_speed: float = 4.5
    focus_speed: float = 2.0
    x_limit: float = 184.0
    top: float = 32.0
    bottom: float = 432.0


DEFAULT_MOVEMENT = Movement()


@dataclass(frozen=True, slots=True)
class Observation:
    player: Point
    inventory: Inventory
    score: int
    enemies: tuple[Rect, ...]
    enemy_bullets: tuple[EnemyBullet, ...]
    enemy_lasers: tuple[EnemyLaser, ...]
    pickups: tuple[Pickup, ...]
    movement: Movement
