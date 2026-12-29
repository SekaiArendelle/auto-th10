"""Game-independent inputs and logical playfield observations for scripted policies."""

from dataclasses import dataclass
from enum import IntFlag, auto
from typing import Protocol

__all__ = [
    "Action", "ContactEnemy", "EnemyBullet", "EnemyLaser", "LaserSchedule", "Inventory", "Movement",
    "Observation", "Pickup", "PickupEffect", "Point", "Rect",
    "Frame", "GameEnv", "Transition",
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
class ContactEnemy(Rect):
    """Aim rectangle with a separate body. None disables contact, not targeting."""

    contact_radius: float | None


@dataclass(frozen=True, slots=True)
class EnemyBullet(Rect):
    """Full extents; for a circle both dimensions are the diameter."""

    dx: float
    dy: float
    circular: bool = False


@dataclass(frozen=True, slots=True)
class LaserSchedule:
    """Frame offsets relative to the observation; contact in [start, end).

    Negative start means widening began in the past. Track identifies the
    same segment across adjacent samples, not across lifetimes.
    """

    track: int
    start: int
    end: int
    widening: int
    full_width: float
    growth: float
    max_length: float
    # Optional native translation starts on the tick after extension reaches
    # max_length. Observed drift is added separately, not replaced.
    velocity: Point | None = None
    # Some hit rectangles trim their near end as their length increases.
    growth_inset: float = 0.0


@dataclass(frozen=True, slots=True)
class EnemyLaser(Rect):
    radian: float
    active: bool = True  # False for visible warnings without a live collision test.
    schedule: LaserSchedule | None = None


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
    # Remaining input opportunities after a hit, independent of affordability.
    deathbomb_frames: int = 0
    invulnerable_frames: int | None = None

    @property
    def can_request_bomb(self) -> bool:
        return self.bomb_reserves > 0 and self.bomb_ready is not False


@dataclass(frozen=True, slots=True)
class Movement:
    """Logical pixels per game frame and limits for the player's centre.

    X is centred, Y grows down. Each game supplies its own movement model.
    """

    normal_speed: float
    focus_speed: float
    x_limit: float
    top: float
    bottom: float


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


class Frame(Protocol):
    """Backend frame retained for recorders; only its projection reaches a policy."""

    @property
    def score(self) -> int: ...

    def to_observation(self) -> Observation: ...


@dataclass(frozen=True, slots=True)
class Transition[F: Frame]:
    """One applied action and the game state on both sides of it.

    `frames` is actual progress of the stage clock. It can be zero when the
    terminal snapshot is discovered after that clock has already frozen; a
    reward model that charges per decision can impose its own minimum.
    """

    observation: F
    action: Action
    next_observation: F
    frames: int
    terminated: bool
    cleared: bool = False


class GameEnv[F: Frame, T: Transition = Transition[F]](Protocol):
    """Only operations required for scripted episodes, not menu or training controls."""

    @property
    def frames(self) -> int: ...

    def reset(self) -> F: ...

    def step(self, action: Action) -> T: ...

    def stop(self) -> None: ...
