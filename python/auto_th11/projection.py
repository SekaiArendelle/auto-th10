"""Project TH11 geometry and resources into the shared policy view."""

import math
from ctypes import c_float

from auto_th import (
    ContactEnemy, EnemyBullet, EnemyLaser, Inventory, LaserSchedule, Movement, Observation, Pickup,
    PickupEffect, Point, Rect,
)
from .types import Beam, Snapshot, Target

# 0x423550 dispatches by item kind. 0x420a00 increases power, 0x4209b0
# awards a life fragment, and 0x420950 awards a full life. Kinds 3 and 9
# raise point value (0x424640); 8 also adds score directly (0x40ceb0).
_POWER = PickupEffect.POWER | PickupEffect.BOMB_RESERVE
_EFFECTS = {
    1: _POWER,
    2: PickupEffect.SCORE,
    3: PickupEffect.SPECIAL,
    4: _POWER,
    5: PickupEffect.LIFE,
    6: _POWER,
    7: PickupEffect.LIFE,
    8: PickupEffect.SPECIAL | PickupEffect.SCORE,
    9: PickupEffect.SPECIAL,
    10: _POWER,
    11: _POWER,
}


def _enemy(target: Target) -> Rect:
    box = target.x, target.y, target.width, target.height
    match target.contact_kind:
        case 0:
            return ContactEnemy(*box, None)
        case 1:
            return ContactEnemy(*box, target.contact_radius)
        case 2:
            # Custom contact handlers bypass the circle; approximate with the aim box.
            return Rect(*box)
        case _:
            raise RuntimeError(f"Unknown TH11 contact kind: {target.contact_kind}")


def _timed_width(width: float) -> float:
    if width > 32:
        # 0x4272c0 subtracts (16 + w) / 3 before 0x432070 halves the width.
        # Match C float rounding and the policy's quarter-width convention.
        inset = c_float(c_float(16 + width).value / 3).value
        width = c_float(2 * (width - inset)).value
        if not math.isfinite(width):
            raise RuntimeError("Invalid TH11 timed laser width")
    return width


def _laser(beam: Beam) -> EnemyLaser:
    # Preserve both tips and the full raw width of untimed moving lines.
    width = beam.raw_width if beam.phase is None else _timed_width(beam.raw_width)
    schedule = None
    if (beam.track is not None and beam.phase in (2, 3, 4) and beam.timer >= 1
            and min(beam.warning, beam.widening, beam.active_frames) >= 0 and beam.target_width > 0):
        # 0x4272c0 tests the counter before increment. First visible frame
        # of each phase has timer 1; the last warning has timer == warning.
        # Phase 3 breaks after switching to 4, so even zero-duration
        # widening keeps one contact frame before the phase 2 check.
        widening = max(1, beam.widening)
        start = 1 - beam.timer
        if beam.phase == 3:
            start += beam.warning
        elif beam.phase == 2:
            start -= widening
        end = start + widening + beam.active_frames
        if end > 0 and (start > 0) == (beam.phase == 3):
            schedule = LaserSchedule(
                beam.track, start, end, widening, _timed_width(beam.target_width),
                max(0.0, beam.growth), max(beam.length, beam.max_length),
            )
    elif beam.phase is None and beam.track is not None and beam.timer >= 0:
        # Moving lines have no known expiry. Offset the sentinel by native
        # lifetime so reused slots cannot contribute stale drift/rotation.
        # Under slow motion, age need not advance with the stage clock;
        # continuity then fails conservatively, retaining native motion.
        schedule = LaserSchedule(
            beam.track, -beam.timer, 2**31 - beam.timer, 0, width,
            max(0.0, beam.growth), max(beam.length, beam.max_length), Point(beam.dx, beam.dy),
        )
    return EnemyLaser(beam.x, beam.y, width, beam.length, beam.angle, active=beam.phase != 3, schedule=schedule)


def project(raw: Snapshot, lives: int) -> Observation:
    return _project(raw, lives, None)


def _project(raw: Snapshot, lives: int, bullets: tuple[EnemyBullet, ...] | None) -> Observation:
    power, maximum, unit = raw.power, raw.max_power, raw.power_unit
    if not (0 < unit <= maximum and 0 <= power <= maximum and raw.speed > 0 and raw.focus_speed > 0):
        raise RuntimeError("Invalid TH11 player state")
    defense = raw.defense
    # 0x431225: rescue bypasses the dialogue gate, not an active bomb or power cost.
    remaining = 8 - defense.timer if defense.state == 4 and 0 <= defense.timer < 8 else 0
    ready = not defense.bomb_active and (remaining > 0 or (defense.state == 1 and not defense.dialogue_blocked))
    return Observation(
        player=Point(raw.x, raw.y),
        inventory=Inventory(
            lives, power / unit, maximum / unit, power // unit,
            bomb_ready=ready, deathbomb_frames=remaining, invulnerable_frames=max(0, defense.invulnerability),
        ),
        score=raw.score * 10,
        enemies=tuple(_enemy(target) for target in raw.targets),
        enemy_bullets=bullets if bullets is not None else tuple(
            EnemyBullet(b.x, b.y, b.width, b.height, b.dx, b.dy, b.circular) for b in raw.bullets
        ),
        enemy_lasers=tuple(_laser(beam) for beam in raw.beams),
        pickups=tuple(Pickup(i.x, i.y, _EFFECTS.get(i.kind, PickupEffect.NONE)) for i in raw.items),
        movement=Movement(raw.speed / 128, raw.focus_speed / 128, 184, 32, 432),
    )
