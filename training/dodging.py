"""The geometry a dodging policy needs, kept out of the policy itself.

A policy that only reacts to how close a bullet is cannot really dodge: what
matters is where the bullet will be while the player is there, and where the
player could be instead. Both questions are arithmetic over an Observation, so they
live here as pure functions - which is also what lets them be tested without a
game and without a policy.

The constants and the shape of the value function are transcribed from TH10AI
(`D:\\projects\\TH10AI\\Src\\GameManager.cpp`), a rule-based player that was
written against this same game by reading the same memory, and each one names
the function it came from. Only the constants are borrowed; the search built on
top of them differs, and `EvasivePolicy` says how.
"""

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from auto_th import (
    Action,
    EnemyBullet,
    ContactEnemy,
    EnemyLaser,
    Movement,
    Observation,
    Pickup,
    Point,
    Rect,
)

Box = tuple[float, float, float, float, float, float, bool, float]
"""One hazard as the search walks it: centre x and y, half width, half height,
travel per frame in x and y, circle flag and radial growth per frame."""

# Recorded TH11 contact circles grew by 4 px/frame, then slowed to 0.15.
# Limit extrapolation of a short burst rather than projecting it indefinitely.
GROWTH_FRAMES = 8

HALF_WIDTH = 200.0
"""Reference map scale for position scoring, not the movement boundary."""

COLLISION_MARGIN = 4.5
"""How far outside its own box the player still counts as hit (GameManager.cpp's
`hitTest`). The reference warns in a comment there not to tune this: larger and
the player gives up room it did not have to, smaller and it walks into bullets
it cannot see far enough ahead to avoid."""

BULLET_LEAD = 1.0
"""What a bullet's own `dx`/`dy` is multiplied by when it is extrapolated.

On Easy stages 1-2, 10,873 of 13,178 sampled moving bullets matched a
next-frame position and velocity at this scale (rounded to 0.01), against
478 at the reference's 0.5. This does not model acceleration.
"""

SCAN_RADIUS = 150.0
MAX_HAZARDS = 24
"""Where the hazards are cut off. A hard stage holds hundreds of bullets and the
search runs every frame in Python, so it ranks local threats by predicted clearance. The reference
radius budgets 54 px for player travel over 12 frames and 96 px for approaching
hazards. It is a performance heuristic, not a guarantee against fast shots."""

BOMB_FRAMES = 3
"""How soon every candidate move has to be hit before a bomb is worth it."""

BOMB_COOLDOWN_FRAMES = 240
"""How long to leave the bomb key alone after spending one: the bomb is pressed
and then not pressed again for this many game frames. The reference uses 240
frames for the same purpose, which is the invulnerability a bomb grants; the
snapshot carries no such flag, so the teacher advances this counter from the
environment's measured frame delta."""

RESOURCE_RANGE_SQR = 390400.0
"""The squared distance at which a resource point stops pulling
(GameManager.cpp's `getPowerValue`). The reference writes it as 390400 rather
than as 625 squared, which is the same distance to within a pixel; it is kept as
written so the two stay comparable."""

THREAT_RANGE_SQR = 20000.0
"""The squared distance at which an enemy counts as close
(GameManager.cpp's `getThreatValue`; about 141 px)."""

CROWDED_Y = 240.0
"""Above this the enemies are still near their own firing line, which is what
makes standing under them dangerous (GameManager.cpp's `getThreatValue`)."""

INCOMING_RADIUS = 45.0
"""How far out a bullet flying this way counts against a spot, in
`attack_value`. The reference's own band is 30 px; this is a little wider because
its moves are coarser than a BFS step. It is deliberately narrow: the term is
what keeps the player from settling in a lane bullets are coming down, and a band
wide enough to reach across the stage starts steering the player around the
whole field instead."""


_ENEMY_AIM_RANGE = 400.0
"""The distance at which lining up with an enemy stops mattering
(GameManager.cpp's `getKillValue`)."""

_DIAGONAL = math.sqrt(0.5)
"""A diagonal step covers the same distance as a straight one, so each axis of
it moves by this much per frame."""

_EPSILON = 1e-9
_LASER_ARC_OFFSET = -5.0 * math.pi / 2.0
"""What the game's laser angle is offset by before the box is rotated
(GameManager.cpp's `updateEnemyLaserBoxes`)."""

DIRECTIONS: tuple[tuple[float, float, Action], ...] = (
    (0.0, 0.0, Action.NONE),
    (1.0, 0.0, Action.RIGHT),
    (_DIAGONAL, -_DIAGONAL, Action.RIGHT | Action.UP),
    (0.0, -1.0, Action.UP),
    (-_DIAGONAL, -_DIAGONAL, Action.LEFT | Action.UP),
    (-1.0, 0.0, Action.LEFT),
    (-_DIAGONAL, _DIAGONAL, Action.LEFT | Action.DOWN),
    (0.0, 1.0, Action.DOWN),
    (_DIAGONAL, _DIAGONAL, Action.RIGHT | Action.DOWN),
)
"""The eight directions the game accepts plus standing still, as (x, y, keys).
y points down, so UP is the negative one; the diagonals carry the same speed as
a straight step, split over two axes."""


def box(
    x: float,
    y: float,
    half_width: float,
    half_height: float,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    circular: bool = False,
    growth: float = 0.0,
) -> Box:
    """Builds a hazard box. A name for the field order, for the tests and the
    snapshot conversion below."""
    return (x, y, half_width, half_height, dx, dy, circular, growth)


def laser_box(laser: EnemyLaser) -> Box:
    """A laser's rectangle, turned by its angle and then wrapped in a box.

    GameManager.cpp's `updateEnemyLaserBoxes` is the reference for the shape:
    a quarter of `width` to either side of the origin and `height` running down
    from it, the four corners rotated around the origin by `radian`, and the
    smallest axis-aligned box around the result. None of us has verified what
    those fields mean inside the game, so a box that is too large is the safe
    error: it only makes the policy more careful than it had to be. A laser does
    not move here - one frame of a snapshot is all there is, and the reference
    does not extrapolate one either.
    """
    half = laser.width / 4.0
    arc = laser.radian + _LASER_ARC_OFFSET
    cos_arc = math.cos(arc)
    sin_arc = math.sin(arc)
    left = top = math.inf
    right = bottom = -math.inf
    for corner_x, corner_y in (
        (laser.x - half, laser.y),
        (laser.x + half, laser.y),
        (laser.x - half, laser.y + laser.height),
        (laser.x + half, laser.y + laser.height),
    ):
        offset_x = corner_x - laser.x
        offset_y = corner_y - laser.y
        x = laser.x + offset_x * cos_arc - offset_y * sin_arc
        y = laser.y + offset_x * sin_arc + offset_y * cos_arc
        left = min(left, x)
        right = max(right, x)
        top = min(top, y)
        bottom = max(bottom, y)
    return box((left + right) / 2.0, (top + bottom) / 2.0, (right - left) / 2.0, (bottom - top) / 2.0)


def ring_target(snapshot: Observation, horizon: int) -> Point | None:
    """Stream around a central shooter while rigid rings are in flight.

    A translating ring shares one velocity, unlike a radial burst. Look for
    a populated circumference around the group's centroid, allowing multiple
    concentric rings. Partial or mixed groups can fail closed to normal play.
    """
    if len(snapshot.enemies) != 1 or len(snapshot.enemy_bullets) < 24 or any(b.active for b in snapshot.enemy_lasers):
        return None
    enemy = snapshot.enemies[0]
    movement = snapshot.movement
    room = min(movement.x_limit - abs(enemy.x), enemy.y - movement.top, movement.bottom - enemy.y)
    if room < 140.0:
        return None
    groups: dict[tuple[float, float], list[EnemyBullet]] = {}
    for bullet in snapshot.enemy_bullets:
        if bullet.dx * bullet.dx + bullet.dy * bullet.dy >= 0.01:
            groups.setdefault((round(bullet.dx, 2), round(bullet.dy, 2)), []).append(bullet)
    for group in groups.values():
        if len(group) < 24:
            continue
        cx = sum(b.x for b in group) / len(group)
        cy = sum(b.y for b in group) / len(group)
        radii = [math.hypot(b.x - cx, b.y - cy) for b in group]
        radius, count = Counter(round(r) for r in radii).most_common(1)[0]
        if radius < 32 or count < 24:
            continue
        sectors = {
            int((math.atan2(b.y - cy, b.x - cx) % math.tau) * 8 / math.tau)
            for b, r in zip(group, radii) if abs(r - radius) <= 1.0
        }
        if len(sectors) == 8:
            # Keep turning in one direction instead of reversing over the
            # previous volley. Leave enough room for a sidestep at the wall.
            travel = movement.focus_speed * horizon
            orbit = room - travel
            if orbit <= radius:
                continue
            angle = math.atan2(snapshot.player.y - enemy.y, snapshot.player.x - enemy.x)
            angle += travel / orbit
            return Point(enemy.x + orbit * math.cos(angle), enemy.y + orbit * math.sin(angle))
    return None


def ring_forecast(
    player: Point, boxes: Sequence[Box], horizon: int, margin: float, *,
    movement: Movement, drift_speed: float = 0.0,
) -> tuple[Box, ...]:
    """Sample the next wave beyond the hard collision horizon for scoring only.

    Do not reuse the walk's reach filter: even an arc beyond it may arrive
    while the player is choosing the next direction. Freeze each sample,
    padding it by the distance a focused player can move in one walk.
    """
    buffer = movement.focus_speed * horizon + margin
    reach = (movement.normal_speed + drift_speed) * horizon
    samples = []
    for frame in (horizon + 6, horizon + 12, horizon + 18):
        for x, y, w, h, dx, dy, circular, growth in boxes:
            if growth:
                w = h = w + growth * min(frame, GROWTH_FRAMES)
            px, py = x + frame * dx, y + frame * dy
            if abs(px - player.x) <= reach + w + buffer and abs(py - player.y) <= reach + h + buffer:
                samples.append(box(px, py, w + buffer, h + buffer, circular=circular))
    return tuple(samples)


def ring_clearance(x: float, y: float, forecast: Sequence[Box]) -> float:
    """Charge for the deepest overlap, not the number of bullets in an arc."""
    depth = 0.0
    for px, py, w, h, _, _, circular, _ in forecast:
        if circular:
            depth = max(depth, w - math.hypot(px - x, py - y))
            continue
        overlap_x = w - abs(px - x)
        if overlap_x > depth:
            depth = max(depth, min(overlap_x, h - abs(py - y)))
    return -2.0 * depth


def _reaches(x: float, y: float, hazard: Box, radius: float) -> bool:
    return (hazard[0] - x) ** 2 + (hazard[1] - y) ** 2 <= radius * radius


def can_collide(enemy: Rect) -> bool:
    return not isinstance(enemy, ContactEnemy) or enemy.contact_radius is not None


def _priority(
    hazard: Box, x: float, y: float, horizon: int, drift: Point, clipped: Sequence[tuple[float, float]],
) -> tuple[float, float]:
    # Under crowding, a distant incoming shot can be more urgent than a
    # closer receding one. Rank by clearance with no directional input; the
    # actual walk below still tests each candidate at discrete frames.
    hx, hy, w, h, dx, dy, circular, growth = hazard
    if clipped:
        best = (math.inf, 0)
        for t, (px, py) in enumerate(clipped):
            rx, ry = hx + dx * t - px, hy + dy * t - py
            if circular:
                clearance = math.hypot(rx, ry) - w - growth * min(t, GROWTH_FRAMES)
            else:
                clearance = max(abs(rx) - w, abs(ry) - h)
            best = min(best, (clearance, t))
        return best
    dx -= drift.x
    dy -= drift.y
    rx, ry = hx - x, hy - y
    if growth:
        return min(
            (math.hypot(rx + dx * t, ry + dy * t) - w - growth * min(t, GROWTH_FRAMES), t)
            for t in range(horizon + 1)
        )
    if not circular:
        # Rectangle clearance is the maximum of four affine functions of
        # time, hence convex. Find its earliest discrete minimum without
        # mistaking closest centre approach for closest edge approach.
        # Include frame zero, as in the clipped and growing-circle paths.
        if rx * dx >= 0 and ry * dy >= 0:
            return max(abs(rx) - w, abs(ry) - h), 0
        lo, hi = 0, horizon
        while lo < hi:
            mid = (lo + hi) // 2
            ax, ay = abs(rx + dx * mid) - w, abs(ry + dy * mid) - h
            bx, by = abs(rx + dx * (mid + 1)) - w, abs(ry + dy * (mid + 1)) - h
            if (ax if ax > ay else ay) <= (bx if bx > by else by):
                hi = mid
            else:
                lo = mid + 1
        return max(abs(rx + dx * lo) - w, abs(ry + dy * lo) - h), lo
    speed_sq = dx * dx + dy * dy
    t = min(horizon, max(0.0, -(rx * dx + ry * dy) / speed_sq)) if speed_sq else 0.0
    rx += dx * t
    ry += dy * t
    clearance = math.hypot(rx, ry) - w if circular else max(abs(rx) - w, abs(ry) - h)
    return clearance, t


def _body_motion(
    enemies: Sequence[Rect], previous: Sequence[Rect], elapsed: int
) -> dict[int, tuple[float, float, float]]:
    """Infer only isolated one-to-one matches. List order is not identity."""
    if not previous or not 0 < elapsed <= 4:
        return {}
    # Short windows and modest displacement gates trade missed fast bodies
    # for fewer false velocities on spawn, teleport or dense crossings.
    reach = 6.0 * elapsed
    order = sorted((old.x, j) for j, old in enumerate(previous) if can_collide(old))
    xs = [x for x, _ in order]
    # Search a narrow strip and store only the two closest distances on
    # either side. Overlapping spawns must not allocate a pair matrix.
    best = [(math.inf, math.inf, -1)] * len(enemies)
    reverse = [(math.inf, math.inf)] * len(previous)
    for i, body in enumerate(enemies):
        if not can_collide(body):
            continue
        for k in range(bisect_left(xs, body.x - reach), bisect_right(xs, body.x + reach)):
            j = order[k][1]
            old = previous[j]
            if type(body) is not type(old) or body.width != old.width or body.height != old.height:
                continue
            distance = (body.x - old.x) ** 2 + (body.y - old.y) ** 2
            if distance > reach * reach:
                continue
            first, second, index = best[i]
            if distance < first:
                best[i] = distance, first, j
            elif distance < second:
                best[i] = first, distance, index
            first, second = reverse[j]
            if distance < first:
                reverse[j] = distance, first
            elif distance < second:
                reverse[j] = first, distance
    # A nearby second body need not invalidate an almost stationary match.
    # Reject competitors within twice the best distance on either side.
    motion = {}
    for i, (distance, second, j) in enumerate(best):
        if j < 0 or second <= 4 * distance or reverse[j][0] != distance or reverse[j][1] <= 4 * distance:
            continue
        body, old = enemies[i], previous[j]
        growth = 0.0
        if isinstance(body, ContactEnemy) and isinstance(old, ContactEnemy):
            assert body.contact_radius is not None and old.contact_radius is not None
            change = (body.contact_radius - old.contact_radius) / elapsed
            # Reject implausible replacements; never bank on continued shrinkage.
            if abs(change) > 8.0:
                continue
            growth = max(0.0, change)
        motion[i] = (body.x - old.x) / elapsed, (body.y - old.y) / elapsed, growth
    return motion


def _scan(snapshot: Observation, radius: float | None, horizon: int, drift: Point) -> float:
    if radius is not None:
        return radius
    # The base scan already covers travel at 4.5 px/frame. Expand only for faster walks.
    extra = max(0.0, snapshot.movement.normal_speed - 4.5)
    return SCAN_RADIUS + horizon * (extra + math.hypot(drift.x, drift.y))


def body_boxes(
    snapshot: Observation, previous: Sequence[Rect] = (), elapsed: int = 0,
    *, radius: float | None = None, horizon: int = 12, drift: Point = Point(0, 0),
) -> tuple[Box, ...]:
    """Keep the body scan separate for the policy's bullet-only fallback."""
    x, y = snapshot.player.x, snapshot.player.y
    scan = _scan(snapshot, radius, horizon, drift)
    near = []
    motion = _body_motion(snapshot.enemies, previous, elapsed)
    for i, enemy in enumerate(snapshot.enemies):
        dx, dy, growth = motion.get(i, (0.0, 0.0, 0.0))
        if isinstance(enemy, ContactEnemy):
            r = enemy.contact_radius
            if r is None:
                continue
            body = box(enemy.x, enemy.y, r, r, dx=dx, dy=dy, circular=True, growth=growth)
        else:
            body = box(enemy.x, enemy.y, enemy.width / 2.0, enemy.height / 2.0, dx=dx, dy=dy)
        reach = scan
        if radius is None:
            reach += math.hypot(dx, dy) * horizon + growth * min(horizon, GROWTH_FRAMES)
            reach += body[2] if body[6] else math.hypot(body[2], body[3])
        if _reaches(x, y, body, reach):
            near.append(body)
    return tuple(near)


def boxes_from(
    snapshot: Observation,
    *,
    lead: float = BULLET_LEAD,
    radius: float | None = None,
    bodies: Sequence[Box] | None = None,
    drift: Point = Point(0, 0),
    limit: int | None = MAX_HAZARDS,
    include_lasers: bool = True,
    horizon: int = 12,
) -> tuple[Box, ...]:
    """Gather local collision hazards, prioritizing close approaches under load.

    Bullets use their supplied velocities. Bodies can move or expand even
    when their aim rectangles stay the same size. The default body scan
    includes their projected extent; an explicit radius limits centres. A
    laser is exempt from both, because its box is long and thin - where its
    centre is says nothing about whether it covers the player. Callers
    testing oriented segments separately can omit the coarse envelopes.
    """
    x, y = snapshot.player.x, snapshot.player.y
    scan_squared = _scan(snapshot, radius, horizon, drift) ** 2
    near = []
    for bullet in snapshot.enemy_bullets:
        if (bullet.x - x) ** 2 + (bullet.y - y) ** 2 > scan_squared:
            continue
        near.append(
            box(
                bullet.x,
                bullet.y,
                bullet.width / 2.0,
                bullet.height / 2.0,
                dx=bullet.dx * lead,
                dy=bullet.dy * lead,
                circular=bullet.circular,
            )
        )
    if bodies is None:
        bodies = body_boxes(snapshot, radius=radius, horizon=horizon, drift=drift)
    near.extend(bodies)
    if limit is not None and len(near) > limit:
        # Relative velocity alone predicts a player drifting through walls.
        # Share the clamped no-input path only when a wall interrupts it.
        m = snapshot.movement
        clipped = ()
        if (drift.x or drift.y) and (
            abs(x + drift.x * horizon) > m.x_limit or not m.top <= y + drift.y * horizon <= m.bottom
        ):
            clipped = tuple(
                (min(m.x_limit, max(-m.x_limit, x + drift.x * t)),
                 min(m.bottom, max(m.top, y + drift.y * t)))
                for t in range(horizon + 1)
            )
        near.sort(key=lambda hazard: _priority(hazard, x, y, horizon, drift, clipped))
        near = near[:limit]
    if include_lasers:
        near.extend(laser_box(laser) for laser in snapshot.enemy_lasers if laser.active)
    return tuple(near)


# Origin, unit axis, length, half width and signed speed along the axis.
Segment = tuple[float, float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class ScheduledBeam:
    first: int
    segments: tuple[Segment, ...]


Beam = Segment | ScheduledBeam


def _extension_motion(laser: EnemyLaser, frames: int) -> tuple[float, float]:
    """Native displacement, excluding drift inferred from adjacent samples."""
    plan = laser.schedule
    assert plan is not None and plan.velocity is not None
    remaining = max(0.0, plan.max_length - laser.height)
    if remaining and plan.growth > 0:
        # Geometry arrives as float32; trimming can put an integral tick
        # count just above its boundary. Bound cancellation by one float32
        # relative rounding unit, while retaining at least one growth tick.
        rounding = (abs(plan.max_length) + abs(laser.height)) * 2**-23
        wait = max(1, math.ceil((remaining - rounding) / plan.growth))
    else:
        wait = frames if remaining else 0
    moving = max(0, frames - wait)
    inset = min(remaining, plan.growth * frames) * plan.growth_inset
    return (plan.velocity.x * moving + math.cos(laser.radian) * inset,
            plan.velocity.y * moving + math.sin(laser.radian) * inset)


def _scheduled(
    laser: EnemyLaser, prior: EnemyLaser | None, elapsed: int, horizon: int,
    player: Point, reach: float,
) -> ScheduledBeam | None:
    """Sample the live portion once, shared by all candidate walks."""
    plan = laser.schedule
    assert plan is not None
    first, stop = max(1, plan.start), min(horizon + 1, plan.end)
    if first >= stop:
        return None
    dx = dy = spin = 0.0
    # Timing continuity rejects recycled slots. Scripts can change the angle
    # directly, even when the native angular velocity is zero.
    if (elapsed > 0 and prior and prior.schedule
            and prior.schedule.end - elapsed == plan.end
            and prior.schedule.start - elapsed == plan.start):
        dx, dy = (laser.x - prior.x) / elapsed, (laser.y - prior.y) / elapsed
        spin = math.remainder(laser.radian - prior.radian, math.tau) / elapsed
        if plan.velocity is not None and prior.schedule.velocity is not None:
            native_x, native_y = _extension_motion(prior, elapsed)
            dx -= native_x / elapsed
            dy -= native_y / elapsed
    ux, uy = math.cos(laser.radian), math.sin(laser.radian)
    rx, ry = player.x - laser.x, player.y - laser.y
    # At most length * |delta angle| of transverse travel, even across +/-pi.
    native_speed = 0.0
    if plan.velocity is not None:
        native_speed = math.hypot(plan.velocity.x, plan.velocity.y) + abs(plan.growth * plan.growth_inset)
    sweep = (math.hypot(dx, dy) + native_speed + abs(spin) * plan.max_length) * (stop - 1)
    if abs(rx * uy - ry * ux) > reach + sweep + max(laser.width, plan.full_width) / 4:
        return None
    segments = []
    for frame in range(first, stop):
        if spin:
            angle = laser.radian + spin * frame
            ux, uy = math.cos(angle), math.sin(angle)
        age = frame - plan.start
        width = plan.full_width
        if age < plan.widening:
            # The transition itself retains the warning width. Linear growth
            # of projected width is conservative for the wide-beam inset.
            width = laser.width if not age else width * age / plan.widening
        length = min(plan.max_length, laser.height + plan.growth * frame)
        native_x, native_y = _extension_motion(laser, frame) if plan.velocity is not None else (0.0, 0.0)
        segments.append((laser.x + dx * frame + native_x, laser.y + dy * frame + native_y,
                         ux, uy, length, width / 4, 0.0))
    return ScheduledBeam(first, tuple(segments))


def beam_hit(beams: Sequence[Beam], x: float, y: float, frame: int, margin: float) -> bool:
    for beam in beams:
        if isinstance(beam, ScheduledBeam):
            offset = frame - beam.first
            if not 0 <= offset < len(beam.segments):
                continue
            beam = beam.segments[offset]
        bx, by, ux, uy, length, width, speed = beam
        rx, ry = x - bx, y - by
        if (abs(rx * uy - ry * ux) <= width + margin
                and -margin <= rx * ux + ry * uy - speed * frame <= length + margin):
            return True
    return False


def _laser_motion(
    lasers: Sequence[EnemyLaser], previous: Sequence[EnemyLaser], elapsed: int,
) -> dict[int, float]:
    """Infer mutually unique anonymous motion, keyed by current sequence index.

    Missing means unknown, including ambiguity; a matched zero is measured.
    """
    if not lasers or not previous or elapsed <= 0:
        return {}
    current = [(i, laser) for i, laser in enumerate(lasers) if laser.active and laser.schedule is None]
    prior = [(j, old) for j, old in enumerate(previous) if old.active and old.schedule is None]
    if not current or not prior:
        return {}
    # Retain the existing respawn/sideways gates. Six px/tick was observed
    # in extra volleys; twelve is a matching heuristic, not a native limit.
    reach = 12.0 * elapsed
    # A bin is at least as wide as the exact angular tolerance, so every
    # compatible angle is in this bin or a wrapped neighbour.
    angle_tolerance = 1e-6
    bin_count = math.floor(math.tau / angle_tolerance)
    bin_width = math.tau / bin_count
    axes = {i: (math.cos(laser.radian), math.sin(laser.radian)) for i, laser in current}

    def normalized_angle(angle: float) -> float:
        normalized = angle % math.tau
        # A tiny negative angle can round up to tau under Python's modulo.
        return 0.0 if normalized == math.tau else normalized

    def angle_bin(angle: float) -> int:
        return math.floor(normalized_angle(angle) / bin_width) % bin_count

    def unique(
        left: list[tuple[int, EnemyLaser]], right: list[tuple[int, EnemyLaser]], reverse: bool,
    ) -> dict[int, int]:
        type Entry = tuple[float, int, EnemyLaser]
        type Index = tuple[
            float, float, float, float, float,
            list[float], list[Entry], list[float], list[Entry], list[float], list[Entry],
        ]
        groups: dict[tuple[float, float, int], list[tuple[int, EnemyLaser]]] = {}
        for j, beam in right:
            groups.setdefault((beam.width, beam.height, angle_bin(beam.radian)), []).append((j, beam))
        indices: dict[tuple[float, float, int], Index] = {}
        for key, group in groups.items():
            angle = (key[2] + 0.5) * bin_width
            ux, uy = math.cos(angle), math.sin(angle)
            across = sorted((-beam.x * uy + beam.y * ux, j, beam) for j, beam in group)
            along = sorted((beam.x * ux + beam.y * uy, j, beam) for j, beam in group)
            angular = sorted((normalized_angle(beam.radian) - angle, j, beam) for j, beam in group)
            scale = max(max(abs(beam.x), abs(beam.y)) for _, beam in group)
            angle_scale = max(abs(beam.radian) for _, beam in group)
            indices[key] = (ux, uy, scale, angle, angle_scale,
                            [p for p, _, _ in across], across,
                            [p for p, _, _ in along], along,
                            [p for p, _, _ in angular], angular)
        matches: dict[int, int] = {}
        for i, beam in left:
            match = None
            ambiguous = False
            bucket = angle_bin(beam.radian)
            for neighbour in ((bucket - 1) % bin_count, bucket, (bucket + 1) % bin_count):
                index = indices.get((beam.width, beam.height, neighbour))
                if index is None:
                    continue
                (ux, uy, scale, angle, angle_scale, cross_coordinates, across,
                 along_coordinates, along, angle_coordinates, angular) = index
                cross = -beam.x * uy + beam.y * ux
                axial = beam.x * ux + beam.y * uy
                # Project both points on the bucket's common axis. Forward
                # matching uses the left beam's axis; reverse uses a right
                # beam's axis, at most half a bin from this representative.
                error = (bin_width if reverse else abs(math.remainder(
                    beam.radian - angle, math.tau,
                )))
                # Widen only the index queries for projection roundoff; exact
                # angle, cross-axis and distance gates below remain unchanged.
                slack = 8 * math.ulp(max(scale, abs(beam.x), abs(beam.y), reach, 1.0))
                cross_bound = 0.1 + reach * error + slack
                first_cross = bisect_left(cross_coordinates, cross - cross_bound)
                stop_cross = bisect_right(cross_coordinates, cross + cross_bound)
                first_along = bisect_left(along_coordinates, axial - reach - slack)
                stop_along = bisect_right(along_coordinates, axial + reach + slack)
                # Bucket coordinates are normalized then centered, so even
                # the 0/tau neighbours have one contiguous angular window.
                # Outward slack covers normalization/subtraction roundoff,
                # including exact-tolerance edges; only the exact gate decides.
                angle_center = math.remainder(normalized_angle(beam.radian) - angle, math.tau)
                angle_slack = 8 * math.ulp(max(angle_scale, abs(beam.radian), math.tau))
                angle_bound = angle_tolerance + angle_slack
                first_angle = bisect_left(angle_coordinates, angle_center - angle_bound)
                stop_angle = bisect_right(angle_coordinates, angle_center + angle_bound)
                order, first, stop = min(
                    ((across, first_cross, stop_cross), (along, first_along, stop_along),
                     (angular, first_angle, stop_angle)),
                    key=lambda window: window[2] - window[1],
                )
                # No raw-record budget: scan the smallest complete window.
                # Dense compatible sets stop on their second exact edge.
                # Range queries can still be quadratic for adversarial sets
                # whose windows overlap but whose exact gates reject every edge.
                for k in range(first, stop):
                    _, j, other = order[k]
                    laser, old = (other, beam) if reverse else (beam, other)
                    if abs(math.remainder(laser.radian - old.radian, math.tau)) > angle_tolerance:
                        continue
                    ax, ay = axes[j if reverse else i]
                    dx, dy = laser.x - old.x, laser.y - old.y
                    if abs(dx * ay - dy * ax) >= 0.1 or math.hypot(dx, dy) > reach:
                        continue
                    if match is not None:
                        ambiguous = True
                        break
                    match = j
                if ambiguous:
                    break
            if match is not None and not ambiguous:
                matches[i] = match
        return matches

    forward = unique(current, prior, False)
    if not forward:
        return {}
    # Only predecessors of forward-unique edges need a reverse query, but
    # every current record must remain indexed to detect competing edges.
    predecessors = set(forward.values())
    backward = unique([(j, previous[j]) for j in predecessors], current, True)
    motion: dict[int, float] = {}
    for i, j in forward.items():
        if backward.get(j) == i:
            laser, old = lasers[i], previous[j]
            ux, uy = axes[i]
            motion[i] = ((laser.x - old.x) * ux + (laser.y - old.y) * uy) / elapsed
    return motion


def laser_paths(
    snapshot: Observation, previous: Sequence[EnemyLaser], elapsed: int, horizon: int, margin: float,
    *, drift_speed: float = 0.0,
) -> tuple[Beam, ...]:
    """Forecast scheduled segments; infer axial translation for anonymous lines."""
    tracked = {laser.schedule.track: laser for laser in previous if laser.schedule}
    motion = _laser_motion(snapshot.enemy_lasers, previous, elapsed)
    paths = []
    reach = (snapshot.movement.normal_speed + drift_speed) * horizon + margin
    for i, laser in enumerate(snapshot.enemy_lasers):
        if laser.schedule:
            path = _scheduled(laser, tracked.get(laser.schedule.track), elapsed, horizon, snapshot.player, reach)
            if path:
                paths.append(path)
            continue
        if not laser.active:
            continue
        ux, uy = math.cos(laser.radian), math.sin(laser.radian)
        x, y = laser.x, laser.y
        width = laser.width / 4.0
        rx, ry = snapshot.player.x - x, snapshot.player.y - y
        if abs(rx * uy - ry * ux) > reach + width:
            continue
        # Unknown correspondence retains the existing static fallback; it
        # does not establish that the beam's future position is safe.
        speed = motion.get(i, 0.0)
        along = rx * ux + ry * uy
        travel = speed * horizon
        if min(0.0, travel) - reach <= along <= laser.height + max(0.0, travel) + reach:
            paths.append((x, y, ux, uy, laser.height, width, speed))
    return tuple(paths)


def survival(
    x: float,
    y: float,
    step_x: float,
    step_y: float,
    boxes: Sequence[Box],
    *,
    horizon: int,
    margin: float = COLLISION_MARGIN,
    beams: Sequence[Beam] = (),
    elapsed: int = 0,
    movement: Movement,
) -> tuple[int, float, float]:
    """Holds one key for `horizon` frames and reports how it goes.

    The answer is the first frame a hazard sits on the player - `horizon + 1`
    when nothing does, so a caller can rank any surviving move above any fatal
    one without a special case - together with the position the move reaches by
    then, which is what the value of the move is read from.

    Stepping frame by frame is what makes the field edge honest: a move into a
    wall slides along it instead of leaving the field, and a closed-form answer -
    the two axes and the times they spend inside the hit band - would have the
    player keep going through the wall. The price is one pass per frame of
    look-ahead, so the horizon is a frame-budget question: at sixty frames the
    whole search costs about half a millisecond, which is a second of play and
    covers a bullet crossing a hundred pixels.

    A bullet is assumed to keep the velocity the snapshot gave it and to stay
    alive for the whole walk; both are approximations, and both err towards
    calling a spot dangerous.
    """
    left, right = -movement.x_limit, movement.x_limit
    top, bottom = movement.top, movement.bottom
    for frame in range(1, horizon + 1):
        x = min(max(x + step_x, left), right)
        y = min(max(y + step_y, top), bottom)
        for hazard_x, hazard_y, half_width, half_height, dx, dy, circular, growth in boxes:
            if growth:
                half_width = half_height = half_width + growth * min(elapsed + frame, GROWTH_FRAMES)
            if (
                abs(rx := x - (hazard_x + dx * frame)) <= half_width + margin
                and abs(ry := y - (hazard_y + dy * frame)) <= half_height + margin
                # TH11 combines squared radii. Use the walk's safety allowance
                # in place of the player radius, not a square around the disc.
                and (not circular or rx * rx + ry * ry <= half_width * half_width + margin * margin)
            ):
                return frame, x, y
        if beams and beam_hit(beams, x, y, frame + elapsed, margin):
            return frame, x, y
    return horizon + 1, x, y


def wall_cost(x: float, y: float, movement: Movement) -> float:
    """Charge for lost escape space on each axis, especially in corners.

    A 60 px buffer leaves roughly one fast walk of room. The quadratic
    taper keeps small incursions cheap while discouraging sliding along
    a boundary. Use the actual movement limits, not the scoring map.
    """
    side = max(0.0, 1.0 - (movement.x_limit - abs(x)) / 60.0)
    end = max(0.0, 1.0 - min(y - movement.top, movement.bottom - y) / 60.0)
    return side * side + end * end


def position_value(x: float, y: float) -> float:
    """How good a spot on the field is with nothing on it (0 to 1).

    GameManager.cpp's `getMapValue`: the value peaks just above the bottom of the
    field (y = 390) and falls off towards the enemies at the top and towards the
    very bottom edge, and it is higher in the middle column than at the sides,
    which is where both shot types concentrate their fire. Above y = 100 the drop
    is steep, because that is the band the enemies fire down through.
    """
    if y <= 100.0:
        return y * 0.9 / 100.0
    depth = (abs(390.0 - y) * (-10.0 / 290.0) + 100.0) / 100.0
    centring = (HALF_WIDTH - abs(x)) / HALF_WIDTH
    return depth * 0.95 + centring * 0.05


AimLane = tuple[float, float, float]
"""Target centre x, top of its shot box and extra lateral cost in pixels."""


def aim_lanes(snapshot: Observation, horizon: int) -> tuple[AimLane, ...]:
    """Consider forward targets only; don't turn back for a passed enemy."""
    # A tuning ramp, not a health estimate. Score each width independently
    # so an unrelated wider target cannot erase a preference between two lanes.
    # Long custom walks must not price narrow targets out of aim range.
    budget = min(60.0, snapshot.movement.normal_speed * horizon)
    lanes = []
    for enemy in snapshot.enemies:
        top = enemy.y - enemy.height / 2
        if top < snapshot.player.y:
            bonus = min(budget, 3.0 * max(0.0, enemy.width - 22.0))
            lanes.append((enemy.x, top, budget - bonus))
    return tuple(lanes)


def aim_value(x: float, y: float, lanes: Sequence[AimLane]) -> float:
    """How well the endpoint lines up with a still reachable shot (0 to 1)."""
    nearest = _ENEMY_AIM_RANGE
    for target, top, cost in lanes:
        if top < y:
            nearest = min(nearest, abs(target - x) + cost)
    return (_ENEMY_AIM_RANGE - nearest) / _ENEMY_AIM_RANGE


def attack_value(x: float, y: float, boxes: Sequence[Box]) -> float:
    """How much the bullets on their way argue against standing there
    (0 to at most -2).

    GameManager.cpp's `getAttackValue`, widened and made decisive. A bullet that
    is heading straight at the spot scores -2 and one heading straight away
    scores 0; the answer is the worst bullet in the band, not their average.
    Averaging is what the reference does for its threat term, where each enemy is
    a judgement of its own, but a bullet coming for the player is the whole
    signal: averaged against a dozen bullets flying away it fades to nothing in
    exactly the heavy stages this is for.

    This is the companion to the survival walk, not a substitute for it. The
    walk answers "does a bullet get here", which is a yes or no per move, and it
    has to look far enough ahead to see the bullet coming at all; this answers
    "how much is this spot in the way", which stays smooth as a bullet closes in
    and keeps the player from settling right beside one it is not going to hit. A
    bullet that is not moving has no course to be out of: it is a wall, and the
    walk already treats it as one. The reference only looks 30 px out; this band
    is wider because the moves here are coarser than a BFS step.
    """
    worst = 0.0
    for hazard_x, hazard_y, _, _, dx, dy, _, _ in boxes:
        speed = math.hypot(dx, dy)
        if speed < _EPSILON:
            continue
        offset_x = x - hazard_x
        offset_y = y - hazard_y
        distance = math.hypot(offset_x, offset_y)
        if distance < _EPSILON:
            return -2.0
        if distance > INCOMING_RADIUS:
            continue
        worst = min(worst, -((offset_x * dx + offset_y * dy) / (distance * speed) + 1.0))
    return worst


def resource_value(
    x: float, y: float, resources: Sequence[Pickup], *, urgency: float = 0.0
) -> float:
    """Add a local pickup incentive to the reference's broad resource pull.

    Squared distance barely rewards the last few pixels of an approach. A
    linear bonus keeps those steps competitive with aiming. Track the nearest
    bomb reserve pickup independently so a closer point item cannot mask it.
    """
    if not resources:
        return 0.0
    nearest = RESOURCE_RANGE_SQR
    nearest_reserve = math.inf
    for resource in resources:
        distance = (resource.x - x) ** 2 + (resource.y - y) ** 2
        if distance < nearest:
            nearest = distance
        if urgency > 0.0 and distance < nearest_reserve and resource.replenishes_bomb_reserve:
            nearest_reserve = distance
    value = (RESOURCE_RANGE_SQR - nearest) / RESOURCE_RANGE_SQR
    if nearest_reserve < 144.0 ** 2:
        value += 0.5 * urgency * (1.0 - math.sqrt(nearest_reserve) / 144.0)
    return value


def threat_value(x: float, y: float, enemies: Sequence[Rect]) -> float:
    """How dangerous the enemies themselves make a spot (0 to at most -3).

    Keep the reference firing angle term, but use the nearest body for
    proximity so another enemy entering range cannot dilute the risk.
    """
    if not enemies:
        return 0.0
    crowded = 0.0
    crowded_count = 0
    nearest = THREAT_RANGE_SQR
    for enemy in enemies:
        if enemy.y <= CROWDED_Y:
            offset_x = x - enemy.x
            offset_y = y - enemy.y
            length = math.hypot(offset_x, offset_y)
            if length < _EPSILON:
                crowded -= 2.0
            else:
                crowded -= (-offset_y / length) + 1.0
            crowded_count += 1
        distance = (x - enemy.x) ** 2 + (y - enemy.y) ** 2
        if distance < nearest and can_collide(enemy):
            nearest = distance
    # Fade smoothly at the edge instead of steering hardest there. The
    # survival walk still rejects actual body collisions before ranking.
    close = (1.0 - math.sqrt(nearest / THREAT_RANGE_SQR)) ** 2
    return (crowded / crowded_count if crowded_count else 0.0) - close


def moves(*, movement: Movement, focus: bool = True) -> tuple[tuple[Action, float, float], ...]:
    """Every key combination worth trying, as (keys, x per frame, y per frame).

    Standing still is one candidate rather than two: holding focus while going
    nowhere moves nobody, and the search is per frame.

    With `focus` off, only the full speed is offered, so the policy never holds
    the focus key at all - the coarse and quick way to play.
    """
    normal = (movement.normal_speed, Action.NONE)
    speeds = ((movement.focus_speed, Action.FOCUS), normal) if focus else (normal,)
    found: list[tuple[Action, float, float]] = []
    for unit_x, unit_y, keys in DIRECTIONS:
        if unit_x == 0.0 and unit_y == 0.0:
            found.append((Action.FOCUS if focus else Action.NONE, 0.0, 0.0))
            continue
        for speed, speed_keys in speeds:
            found.append((keys | speed_keys, unit_x * speed, unit_y * speed))
    return tuple(found)
