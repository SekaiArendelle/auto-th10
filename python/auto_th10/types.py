from ctypes import c_float
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, Mapping, Sequence

from auto_th import (
    EnemyBullet, EnemyLaser, Inventory, Movement, Observation, Pickup,
    PickupEffect, Point, Rect,
)

# TH10AI's Reimu speeds; bounds measured in TH10 1.00a Easy by holding
# each direction with Reimu A until consecutive snapshots stopped moving.
TH10_MOVEMENT = Movement(normal_speed=4.5, focus_speed=2.0, x_limit=184, top=32, bottom=432)

_POWER_UNIT = 20
BOMB_POWER_COST = _POWER_UNIT


def _laser_envelope(laser: EnemyLaser) -> EnemyLaser:
    if laser.width <= 32:
        return laser
    width = laser.width
    ideal = width - (width + 16) / 3
    # 0x41e902..0x41e914 multiplies by float32 1/3, then stores to
    # float32. Enclose its upward rounding as well as the ideal formula.
    native = c_float(width - (width + 16) * c_float(1 / 3).value).value
    return replace(laser, width=max(width, 2 * ideal, 2 * native))


class ResourceKind(IntEnum):
    """TH10 pickup IDs, not sprite indices. ID 6 has no pickup effect."""

    UNKNOWN = 0
    SMALL_POWER = 1
    POINT = 2
    FAITH = 3
    LARGE_POWER = 4
    LARGE_POINT = 5
    EXTRA_LIFE = 7
    CANCEL = 8
    SMALL_FAITH = 9
    SMALL_POWER_ALT = 10
    LARGE_POWER_ALT = 11


_POWER_KINDS = frozenset({
    ResourceKind.SMALL_POWER, ResourceKind.LARGE_POWER,
    ResourceKind.SMALL_POWER_ALT, ResourceKind.LARGE_POWER_ALT,
})


@dataclass(frozen=True, slots=True)
class Resource(Point):
    """Keep unknown IDs available to recorders without guessing their effects."""

    raw_kind: int

    @property
    def kind(self) -> ResourceKind:
        return ResourceKind(self.raw_kind) if self.raw_kind in ResourceKind else ResourceKind.UNKNOWN

    @property
    def is_power(self) -> bool:
        return self.raw_kind in _POWER_KINDS

    def to_pickup(self) -> Pickup:
        return Pickup(self.x, self.y, _EFFECTS.get(self.raw_kind, PickupEffect.NONE))


_EFFECTS = {
    **dict.fromkeys(_POWER_KINDS, PickupEffect.POWER | PickupEffect.BOMB_RESERVE),
    ResourceKind.EXTRA_LIFE: PickupEffect.LIFE,
    ResourceKind.POINT: PickupEffect.SCORE,
    ResourceKind.LARGE_POINT: PickupEffect.SCORE,
    ResourceKind.FAITH: PickupEffect.SPECIAL,
    ResourceKind.SMALL_FAITH: PickupEffect.SPECIAL,
    ResourceKind.CANCEL: PickupEffect.SPECIAL | PickupEffect.SCORE,
}


@dataclass(frozen=True, slots=True)
class ScreenState:
    """The screen the game is driving, and the cursor that screen keeps.

    `kind` is the raw name the C side reports (see `session.ScreenKind`), and
    `cursor` means whatever that screen's cursor is: the menu entry or the name
    entry's grid cell. A stage keeps neither, so the number is then meaningless
    rather than absent - read `kind` first, which is what makes this the one
    observation that tells an ending's menu from the name entry behind it.
    """

    kind: str
    cursor: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    player: Point
    score: int
    power: int
    lives: int
    game_over: bool
    enemies: tuple[Rect, ...]
    enemy_bullets: tuple[EnemyBullet, ...]
    enemy_lasers: tuple[EnemyLaser, ...]
    resources: tuple[Resource, ...]
    cleared: bool = False

    @property
    def movement(self) -> Movement:
        return TH10_MOVEMENT

    def to_observation(self) -> Observation:
        """Project raw data, conservatively enveloping unknown TH10 laser classes.

        The timed wide class uses (w - (w + 16) / 3) / 2 as its
        transverse half-width for w >= 32; shared geometry uses width / 4.
        Class identity is not exposed, so apply the wider envelope to all
        wide beams. This can create false positives for other classes; it
        does not resolve their identity or establish safety for all spells.
        Raw snapshots and non-laser hazard arrays remain unchanged.
        """
        return Observation(
            player=self.player,
            inventory=Inventory(
                lives=self.lives, power=self.power / _POWER_UNIT, max_power=5.0,
                bomb_reserves=self.power // BOMB_POWER_COST,
            ),
            score=self.score,
            enemies=self.enemies,
            enemy_bullets=self.enemy_bullets,
            enemy_lasers=tuple(_laser_envelope(laser) for laser in self.enemy_lasers),
            pickups=tuple(item.to_pickup() for item in self.resources),
            movement=self.movement,
        )

    @classmethod
    def from_native(cls, value: Mapping[str, Any]) -> Snapshot:
        def point(item: Sequence[float]) -> Point:
            return Point(float(item[0]), float(item[1]))

        return cls(
            player=point(value["player"]),
            score=int(value["score"]),
            power=int(value["power"]),
            lives=int(value["lives"]),
            game_over=bool(value["game_over"]),
            cleared=bool(value["cleared"]),
            enemies=tuple(Rect(*map(float, item)) for item in value["enemies"]),
            enemy_bullets=tuple(EnemyBullet(*map(float, item)) for item in value["enemy_bullets"]),
            enemy_lasers=tuple(EnemyLaser(*map(float, item)) for item in value["enemy_lasers"]),
            resources=tuple(
                Resource(float(x), float(y), int(kind)) for x, y, kind in value["resources"]
            ),
        )
