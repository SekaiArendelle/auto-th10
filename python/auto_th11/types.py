"""TH11 records in native units, before policy projection."""

from dataclasses import dataclass
from typing import NamedTuple


class Status(NamedTuple):
    clock: int
    menu: int | None
    cursor: int
    lives: int
    stage: int
    cleared: bool = False

    @property
    def playing(self) -> bool:
        return self.menu == 0 and self.lives >= 0 and not self.cleared

    @property
    def resumable(self) -> bool:
        return self.menu == 3 and self.cursor == 0 and self.lives >= 0 and not self.cleared


@dataclass(frozen=True, slots=True)
class Defense:
    state: int
    timer: int
    invulnerability: int
    bomb_active: int
    dialogue_blocked: int


@dataclass(frozen=True, slots=True)
class Target:
    x: float
    y: float
    width: float
    height: float
    contact_kind: int
    contact_radius: float
    flags: int
    contact_timer: int


@dataclass(frozen=True, slots=True)
class Bullet:
    x: float
    y: float
    width: float
    height: float
    dx: float
    dy: float
    circular: bool
    flags: int


@dataclass(frozen=True, slots=True)
class Item:
    x: float
    y: float
    kind: int


@dataclass(frozen=True, slots=True)
class Beam:
    x: float
    y: float
    raw_width: float
    length: float
    angle: float
    phase: int | None  # Moving beams have no timed phase.
    track: int | None = None
    timer: int = 0  # Timed phase age or moving lifetime, in native speed-scaled ticks.
    warning: int = 0
    widening: int = 0
    active_frames: int = 0
    growth: float = 0.0
    max_length: float = 0.0
    target_width: float = 0.0
    # Moving growth and velocity are game-speed-scaled displacement per tick.
    dx: float = 0.0
    dy: float = 0.0


@dataclass(frozen=True, slots=True)
class Snapshot:
    score: int
    power: int
    max_power: int
    power_unit: int
    x: float
    y: float
    speed: int
    focus_speed: int
    defense: Defense
    targets: tuple[Target, ...]
    bullets: tuple[Bullet, ...]
    items: tuple[Item, ...]
    beams: tuple[Beam, ...]
