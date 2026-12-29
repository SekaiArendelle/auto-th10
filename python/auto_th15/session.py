"""Sample a TH15 frame and project native geometry for the shared policy."""

from dataclasses import dataclass

from auto_th import (
    ContactEnemy, EnemyBullet, EnemyLaser, Inventory, LaserSchedule, Movement, Observation, Pickup,
    PickupEffect, Point, Rect,
)

from . import _native


@dataclass(frozen=True, slots=True)
class Status:
    clock: int
    stage: int
    chapter: int
    difficulty: int
    mode: int
    loaded: bool
    menu: int
    page: int
    cursor: int

    @property
    def supported(self) -> bool:
        return self.loaded and 1 <= self.stage <= 6 and 0 <= self.difficulty <= 3 and self.mode == 0x100

    @property
    def playing(self) -> bool:
        return self.supported and self.menu == 0 and self.clock > 0

    @property
    def resumable(self) -> bool:
        return self.supported and (self.menu, self.page, self.cursor) == (1, 6, 0)

    @property
    def failed(self) -> bool:
        # The failed chapter freezes before its interactive retry page appears.
        return self.supported and self.menu == 2 and self.page in (2, 6)


@dataclass(frozen=True, slots=True)
class Frame:
    state: Status
    view: Observation

    @property
    def score(self) -> int:
        return self.view.score

    def to_observation(self) -> Observation:
        return self.view


# Logical boundaries and axis speeds for the tested Easy Pointdevice shot.
_MOVEMENT = Movement(4.5, 2.0, 184, 32, 432)
# Item collection switch at 0x43feca. Six advances the fragment counter
# (0x44fbc0), seven grants a full bomb (0x44fb80); power is separate.
_EFFECTS = {
    1: PickupEffect.POWER | PickupEffect.SCORE,
    2: PickupEffect.SCORE,
    3: PickupEffect.POWER | PickupEffect.SCORE,
    5: PickupEffect.LIFE,
    6: PickupEffect.BOMB_RESERVE,
    7: PickupEffect.BOMB_RESERVE,
    8: PickupEffect.POWER,
}


def status(session: _native.Session) -> Status:
    return Status(*session.status())


class SceneChanged(RuntimeError):
    def __init__(self, state: Status) -> None:
        super().__init__(f"Cannot sample TH15 in this scene: {state}")
        self.state = state


def sample(session: _native.Session) -> Frame:
    for _ in range(4):
        before = status(session)
        if not (before.playing or before.resumable or before.failed):
            raise SceneChanged(before)
        raw = session.snapshot()
        if status(session) == before:
            return Frame(before, project(raw))
    raise RuntimeError("TH15 changed frames during every snapshot")


type LaserRow = tuple[float, float, float, float, float, int, int, int, int, float, float, float, float, float]


type Snapshot = tuple[
    int, int, int, int, int, float, float,
    tuple[tuple[float, float, int], ...],
    tuple[tuple[float, float, float, float, int], ...],
    tuple[tuple[float, float, float, float, float, float, int, bool], ...],
    tuple[LaserRow, ...],
    tuple[tuple[float, float, int, int], ...],
    tuple[int, int, int, bool],
]


def _laser(row: LaserRow) -> EnemyLaser:
    x, y, width, length, angle, _, _, track, age, growth, limit, dx, dy, inset = row
    # The shared policy uses a quarter-width on each side of the axis.
    width *= 2
    schedule = None
    if track:
        # Line IDs and angles can repeat within one volley. Match the live
        # slot only while age advances with the stage clock. There is no
        # known expiry; use the timer range rather than a fixed horizon.
        schedule = LaserSchedule(track, -age, 2**31 - age, 0, width, growth, limit, Point(dx, dy), inset)
    return EnemyLaser(x, y, width, length, angle, schedule=schedule)


def project(raw: Snapshot) -> Observation:
    score, power, maximum, lives, bombs, x, y, targets, contacts, bullets, lasers, items, defense = raw
    state, age, immunity, gate = defense
    # 0x454a70 accepts X in state 1 or on ticks 0..7 of state 4. The
    # collision immunity timer expires earlier and must not gate rescue.
    remaining = 8 - age if state == 4 and 0 <= age < 8 else 0
    # 0x44fa60 converts a life fragment into a bomb fragment at the life cap.
    fragment = PickupEffect.BOMB_RESERVE if lives >= 8 else PickupEffect.LIFE
    enemies: list[Rect] = []
    contact_positions: set[tuple[float, float]] = set()
    # The shared policy uses the same entries for aim and contact. Keep
    # contact-only bodies as hazards even though they can also attract aim.
    for cx, cy, width, height, shape in contacts:
        if shape == 0:
            contact_positions.add((cx, cy))
            enemies.append(ContactEnemy(cx, cy, width, height, width / 2))
        elif shape == 1:
            # Unknown rotation: enclose the native box by a circle.
            contact_positions.add((cx, cy))
            enemies.append(ContactEnemy(cx, cy, width, height, (width**2 + height**2)**0.5 / 2))
        # Custom callbacks expose no geometry; retain only verified aim points below.
    enemies.extend(ContactEnemy(tx, ty, 0, 0, None) for tx, ty, _ in targets if (tx, ty) not in contact_positions)
    return Observation(
        player=Point(x, y),
        inventory=Inventory(
            lives, power / 100, maximum / 100, bombs,
            bomb_ready=gate and (state == 1 or remaining > 0),
            deathbomb_frames=remaining, invulnerable_frames=max(0, immunity),
        ),
        score=score * 10,
        enemies=tuple(enemies),
        enemy_bullets=tuple(
            EnemyBullet(bx, by, w * 2 if flags & 0x10 else w, w * 2 if flags & 0x10 else h,
                        dx, dy, bool(flags & 0x10))
            for bx, by, w, h, dx, dy, flags, enabled in bullets if enabled
        ),
        enemy_lasers=tuple(_laser(row) for row in lasers),
        pickups=tuple(
            Pickup(ix, iy, fragment if kind == 4 else _EFFECTS.get(kind, PickupEffect.NONE))
            for ix, iy, kind, _ in items
        ),
        movement=_MOVEMENT,
    )
