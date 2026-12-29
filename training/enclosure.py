"""Narrow contracting-enclosure recognition and finite-horizon route witnesses.

This is not a general ring solver or an impossibility test. Recognition tolerances
below are deliberately conservative heuristics, not measured game mechanics.
A certificate means modeled survival and exterior at one endpoint only; callers
must replan, retain their ordinary fallback, and never interpret abstention as safety.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from auto_th import Action, EnemyBullet, Movement, Point

from . import dodging


@dataclass(frozen=True, slots=True)
class Shell:
    """Exterior bound at a particular horizon/margin, using every actual member."""

    x: float
    y: float
    outer_squared: float
    horizon: int
    margin: float


@dataclass(frozen=True, slots=True)
class Certificate:
    action: Action
    x: float
    y: float
    turn_after: int | None = None
    second_action: Action | None = None


def detect_shells(
    bullets: Sequence[EnemyBullet], player: Point, *, horizon: int, margin: float,
) -> tuple[Shell, ...]:
    """Recognize full, near-uniform circles with a common affine contraction.

    Intentionally misses rotating, partial, uneven and noisy shells. The caller
    must additionally abstain for >64 total entities, nondefault bullet lead, or
    an existing translating-ring target. No extrapolation through collapse is
    permitted, even when a member's linear trajectory would reopen the ring.
    """
    if not 8 <= len(bullets) <= 64 or not 1 <= horizon <= 24 or margin < 0:
        return ()
    remaining = set(range(len(bullets)))
    shells = []
    for i, a in enumerate(bullets):
        if i not in remaining:
            continue
        for j in sorted(remaining):
            if j <= i:
                continue
            b = bullets[j]
            rx, ry = b.x - a.x, b.y - a.y
            denominator = rx * rx + ry * ry
            # Short baselines make the affine fit needlessly sensitive.
            if denominator < 64:
                continue
            k = -((b.dx - a.dx) * rx + (b.dy - a.dy) * ry) / denominator
            if k <= 0:
                continue
            bx, by = a.dx + k * a.x, a.dy + k * a.y
            ids = sorted(q for q in remaining if math.hypot(
                bullets[q].dx + k * bullets[q].x - bx,
                bullets[q].dy + k * bullets[q].y - by,
            ) < 0.08)
            if len(ids) < 8:
                continue
            members = [bullets[q] for q in ids]
            cx = sum(b.x for b in members) / len(members)
            cy = sum(b.y for b in members) / len(members)
            radii = [math.hypot(b.x - cx, b.y - cy) for b in members]
            radius = sum(radii) / len(members)
            if radius < 16 or max(abs(r - radius) for r in radii) > 0.03 * radius:
                continue
            closing = k * radius
            if closing < 0.25:
                continue
            members.sort(key=lambda b: math.atan2(b.y - cy, b.x - cx))
            angles = [math.atan2(b.y - cy, b.x - cx) for b in members]
            if max((angles[(q + 1) % len(angles)] - angle) % math.tau
                   for q, angle in enumerate(angles)) > math.pi / 3 + 0.01:
                continue
            # Near-circular fits alone need not be convex (dense, radially
            # jittered samples can be concave). Require actual strict turns.
            if not all(
                (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) > 0
                for a, b, c in zip(members, members[1:] + members[:1], members[2:] + members[:2])
            ):
                continue
            # Strictly inside the actual convex member-centre polygon, not the
            # fitted circle (which would admit points outside a polygon edge).
            inside = all(
                (b.x - a.x) * (player.y - a.y) - (b.y - a.y) * (player.x - a.x) > 0
                for a, b in zip(members, members[1:] + members[:1])
            )
            remaining.difference_update(ids)
            if inside:
                ux = sum(b.dx for b in members) / len(members)
                uy = sum(b.dy for b in members) / len(members)
                ex, ey = cx + ux * horizon, cy + uy * horizon
                supports = [
                    math.sqrt((b.width / 2) ** 2 + margin ** 2) if b.circular
                    else math.hypot(b.width / 2 + margin, b.height / 2 + margin)
                    for b in members
                ]
                # Before the fitted collapse, with room for the full support.
                if radius - closing * horizon <= max(supports):
                    return ()
                # Fit residuals must not let any actual member cross its
                # closest-approach plane while the fitted circle is still open.
                if any((b.x - cx) * (b.x + b.dx * horizon - ex)
                       + (b.y - cy) * (b.y + b.dy * horizon - ey) <= 0
                       for b in members):
                    return ()
                outer = max(
                    math.hypot(b.x + b.dx * horizon - ex, b.y + b.dy * horizon - ey) + support
                    for b, support in zip(members, supports)
                )
                shells.append(Shell(ex, ey, outer * outer, horizon, margin))
            break
    return tuple(shells)


def certified_routes(
    player: Point, movement: Movement, moves: Sequence[tuple[Action, float, float]],
    full_boxes: Sequence[dodging.Box], beams: Sequence[dodging.Beam],
    shells: Sequence[Shell], *, horizon: int, margin: float,
) -> tuple[Certificate, ...]:
    """Return all straight witnesses, otherwise the first bounded two-leg witness.

    Moves MUST already include environmental drift. full_boxes MUST include all
    actual bullets and history-derived body velocity/growth: radius=inf, no limit,
    default bullet lead. Pass the caller's laser predictions/clock unchanged.
    Never pass capped/local boxes as certificate geometry. Caller-owned inputs
    are not mutated. At most 17 moves and prefixes 2/4/6 are searched.

    Prefer these witnesses over ordinary interior survivors, ranking straight
    witnesses with the caller's existing endpoint score. No witness means use the
    ordinary fallback, not that escape is impossible. Turn metadata is evidence,
    not permission to defer the next observation until the turn.
    """
    if (not shells or not 1 <= horizon <= 24 or not 1 <= len(moves) <= 17
            or len(full_boxes) + len(beams) > 64 or margin < 0
            or any(s.horizon != horizon or s.margin != margin for s in shells)):
        return ()

    def exited(x: float, y: float) -> bool:
        return all((x - s.x) ** 2 + (y - s.y) ** 2 > s.outer_squared for s in shells)

    def endpoint(x: float, y: float, vx: float, vy: float, frames: int) -> tuple[float, float]:
        return (max(-movement.x_limit, min(movement.x_limit, x + vx * frames)),
                max(movement.top, min(movement.bottom, y + vy * frames)))

    # Absolute-frame collision geometry is invariant across every candidate,
    # including both legs. Consume growth once here, never at a shifted origin.
    predictions = tuple(
        tuple((hx + dx * t, hy + dy * t,
               (w + growth * min(t, dodging.GROWTH_FRAMES)) + margin,
               ((w if growth else h) + growth * min(t, dodging.GROWTH_FRAMES)) + margin,
               (w + growth * min(t, dodging.GROWTH_FRAMES)) ** 2 + margin ** 2 if circular else None)
              for hx, hy, w, h, dx, dy, circular, growth in full_boxes)
        for t in range(1, horizon + 1)
    )
    beam_frames = []
    for t in range(1, horizon + 1):
        segments = []
        for beam in beams:
            if isinstance(beam, dodging.ScheduledBeam):
                offset = t - beam.first
                if not 0 <= offset < len(beam.segments):
                    continue
                beam = beam.segments[offset]
            bx, by, ux, uy, length, width, speed = beam
            segments.append((bx, by, ux, uy, length, width + margin, speed * t))
        beam_frames.append(tuple(segments))

    def walk(
        x: float, y: float, vx: float, vy: float, start: int, stop: int,
    ) -> tuple[bool, float, float]:
        for frame in range(start, stop):
            x, y = endpoint(x, y, vx, vy, 1)
            for hx, hy, w, h, radius_squared in predictions[frame]:
                rx, ry = x - hx, y - hy
                if (abs(rx) <= w and abs(ry) <= h
                        and (radius_squared is None or rx * rx + ry * ry <= radius_squared)):
                    return False, x, y
            for bx, by, ux, uy, length, width, travel in beam_frames[frame]:
                rx, ry = x - bx, y - by
                if (abs(rx * uy - ry * ux) <= width
                        and -margin <= rx * ux + ry * uy - travel <= length + margin):
                    return False, x, y
        return True, x, y

    prefixes = tuple(p for p in (2, 4, 6) if p < horizon)
    straight = []
    for key, vx, vy in moves:
        if not exited(*endpoint(player.x, player.y, vx, vy, horizon)):
            continue
        survived, x, y = walk(player.x, player.y, vx, vy, 0, horizon)
        if survived and exited(x, y):
            straight.append(Certificate(key, x, y))
    if straight:
        return tuple(straight)
    for prefix in prefixes:
        remaining = horizon - prefix
        for key, vx, vy in moves:
            px, py = endpoint(player.x, player.y, vx, vy, prefix)
            candidates = tuple((second, wx, wy) for second, wx, wy in moves
                               if exited(*endpoint(px, py, wx, wy, remaining)))
            if not candidates:
                continue
            survived, x, y = walk(player.x, player.y, vx, vy, 0, prefix)
            if not survived:
                continue
            for second, wx, wy in candidates:
                survived, ex, ey = walk(x, y, wx, wy, prefix, horizon)
                if survived and exited(ex, ey):
                    return (Certificate(key, ex, ey, prefix, second),)
    return ()
