"""Sample a TH15 frame and project native geometry for the shared policy."""

from ctypes import c_float
from dataclasses import dataclass
from math import inf, nextafter

from auto_th import (
    ContactEnemy, EnemyBullet, EnemyLaser, Inventory, LaserSchedule, Movement, Observation, Pickup,
    PickupEffect, Point, Rect,
)

from . import _native
from .types import LaserRow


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


type Snapshot = tuple[
    int, int, int, int, int, float, float,
    tuple[tuple[float, float, int], ...],
    tuple[tuple[float, float, float, float, int], ...],
    tuple[tuple[float, float, float, float, float, float, int, bool], ...],
    tuple[LaserRow, ...],
    tuple[tuple[float, float, int, int], ...],
    tuple[int, int, int, bool],
]


def _infinite_width(full: float, ramp: int) -> float:
    """Enclose native reduction/ramp rounding when native intermediates are finite.

    Extreme widths whose native ramp multiplication overflows are outside this
    forecast contract; finite input widths alone do not establish that condition.
    """
    if full == 0:
        return 0
    # 445bb9 ADDSS, 445bbd DIVSS, 445bc5 SUBSS each round to
    # binary32; the thin branch is one MULSS by 1/2 (445bac).
    reduced = (c_float(full / 2).value if full <= 32 else
               c_float(full - c_float(c_float(full + 16).value / 3).value).value)
    # For finite nonnegative widths AND finite native ramp intermediates,
    # u=2^-24, eta=2^-149, and:
    # |native_reduce(w)-ideal_reduce(w)| <= 4*u*w + 2*eta.
    # Above 32, bound the add/div errors by (2*u+u*u)*(w+16)/3,
    # then the subtraction error by u times its result; below 32
    # halving is exact except for <=eta/2 underflow.
    # Ramp has THREE roundings (445a5b MULSS, 445a64 CVTDQ2PS,
    # 445a67 DIVSS). At t=time/ramp its visual width is at most
    # full*t*(1+4*u)+2*eta, since (1+u)^2/(1-u) < 1+4*u.
    # Ideal reduction is convex, zero at zero, and 1-Lipschitz, so
    # reduce(full*t) <= t*reduce(full). Combining the two bounds
    # gives native_reduce(ramp_width) <= t*(ideal_reduce(full)
    # +9*u*full+5*eta*ramp). Replacing ideal target by its actual
    # binary32 reduction costs <=4*u*full+2*eta, hence 13 and 7.
    # t>=1/ramp on positive contact ticks; t=0 has exactly zero width.
    # This also covers <=32 ramps, where there is NO convexity slack.
    # Do the bound in binary64, not float32 (large finite inputs must
    # not overflow just because the envelope exceeds FLT_MAX).
    # The strict 9*u bound has ample binary64 evaluation slack; round
    # the final value outward as well. No gameplay/pixel margin added.
    return nextafter(2 * (reduced + 13 * 2**-24 * full + 7 * 2**-149 * max(1, ramp)), inf)


def _infinite_schedule(beam: LaserRow) -> LaserSchedule | None:
    if beam.phase == 5:
        return None
    full_width = _infinite_width(beam.full_width, beam.widening)
    # 0x441873 advances the clocks AFTER update/collision. At the next
    # update the sampled timer is tested, not timer+1. Warning -> ramp
    # retains current width and exits; ramp -> active falls through to
    # the active check, so active=0 can fade immediately. Even ramp=0
    # has one ramp contact tick after a warning (unlike an active tick).
    ramp = max(1, beam.widening)
    active = max(0, beam.active)  # Signed thresholds <=0 test true at reset.
    start = 1 - beam.timer
    if beam.phase == 3:
        start = max(1, start + beam.warning)
        end = start + ramp + active
    elif beam.phase == 4:
        end = max(1, 1 + beam.widening - beam.timer) + active
    else:
        start -= ramp
        end = max(1, 1 + beam.active - beam.timer)
    # Shared schedules interpolate reduced width, not native visual width.
    # The native reduction is convex: this is an upper envelope during
    # widening, with the operation-rounding bound from _infinite_width.
    # Separate float/integer clocks or a
    # non-unit rate cannot be represented faithfully by that primitive.
    # Retain a full-width future envelope rather than erase the hazard or
    # assert an unverified activation/expiry. Native motion is NOT supplied:
    # +5e0 translation, +5f0 rotation and attachment remain unmodeled.
    if beam.clock_rate != 1 or beam.phase_time != beam.timer:
        return LaserSchedule(beam.track, 1, 2**31, 0, max(full_width, beam.width * 2), 0, beam.length)
    return LaserSchedule(beam.track, start, end, ramp, full_width, 0, beam.length)


def _laser(row: LaserRow) -> EnemyLaser:
    beam = LaserRow(*row)
    width = beam.width * 2  # The shared policy uses a quarter-width per side.
    schedule = None
    active = True
    if beam.kind == 1 and beam.track:
        active = beam.phase in (2, 4)
        schedule = _infinite_schedule(beam)
    elif beam.kind == 0 and beam.track:
        # Line IDs and angles can repeat within one volley. Match the live
        # slot only while age advances with the stage clock.
        schedule = LaserSchedule(beam.track, -beam.age, 2**31 - beam.age, 0, width,
                                 beam.growth, beam.limit, Point(beam.dx, beam.dy), beam.inset)
    return EnemyLaser(beam.x, beam.y, width, beam.length, beam.angle, active=active, schedule=schedule)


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
