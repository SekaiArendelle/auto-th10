"""Bounded last-resort movement search for the scripted policy."""

import math
from collections.abc import Sequence

from auto_th import Action, EnemyLaser, Observation, Point

from . import dodging


# Count attempted steps, not wall time: the same observation must replay the
# same way under load. Start with 40 probes per standard move (two full
# direction sweeps plus a short continuation), redistributing unused probes.
_STEP_BUDGET = 680


def edge_choice(
    snapshot: Observation,
    candidates: Sequence[tuple[int, float, bool, Action]],
    moves: Sequence[tuple[Action, float, float]],
    boxes: Sequence[dodging.Box],
    previous: Sequence[EnemyLaser],
    elapsed: int,
    horizon: int,
    margin: float,
    drift: Point,
) -> Action:
    """Prefer an exit from a near-wall endpoint, never veto a short survivor.

    Probe just the top three straight walks, in score order. Holding still
    or taking a cardinal exit is sufficient evidence. Failure isn't proof
    of a trap: the shortlist misses turns and new bullets can still spawn.
    """
    best = max(candidates, key=lambda move: move[1:3])[3]
    if len(candidates) < 2 or not (boxes or snapshot.enemy_lasers) or len(boxes) > dodging.MAX_HAZARDS:
        return best
    m = snapshot.movement
    px, py = snapshot.player.x, snapshot.player.y
    velocities = {key: (vx, vy) for key, vx, vy in moves}

    def endpoint(key: Action) -> tuple[float, float]:
        vx, vy = velocities[key]
        return (
            min(max(px + vx * horizon, -m.x_limit), m.x_limit),
            min(max(py + vy * horizon, m.top), m.bottom),
        )

    x, y = endpoint(best)
    if min(m.x_limit - abs(x), y - m.top, m.bottom - y) > 30.0:
        return best
    extra = min(12, horizon)
    beams = ()
    if snapshot.enemy_lasers:
        # A beam out of reach on the first walk can still close an exit.
        beams = dodging.laser_paths(
            snapshot, previous, elapsed, horizon + extra, margin,
            drift_speed=math.hypot(drift.x, drift.y),
        )
        if len(boxes) + len(beams) > dodging.MAX_HAZARDS:
            return best
    later = tuple(
        (x + vx * horizon, y + vy * horizon, w, h, vx, vy, circle, growth)
        for x, y, w, h, vx, vy, circle, growth in boxes
    )
    exits = [(drift.x, drift.y)]
    exits.extend((vx, vy) for key, vx, vy in moves if key in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT))
    visited = set()
    for _, _, _, key in sorted(candidates, key=lambda move: move[1:3], reverse=True):
        if len(visited) == 3:
            break
        x, y = endpoint(key)
        if (x, y) in visited:
            continue
        visited.add((x, y))
        for vx, vy in exits:
            hit, _, _ = dodging.survival(
                x, y, vx, vy, later, horizon=extra, margin=margin,
                movement=m, beams=beams, elapsed=horizon,
            )
            if hit > extra:
                return key
    return best


def turn_survivors(
    snapshot: Observation,
    boxes: Sequence[dodging.Box],
    beams: Sequence[dodging.Beam],
    moves: Sequence[tuple[Action, float, float]],
    ranked: Sequence[tuple[int, float, bool, Action]],
    horizon: int,
    margin: float,
) -> tuple[Action, ...]:
    """Return first keys with a witnessed escape, in the original move order.

    Call after straight walks and brakes fail. `ranked` is parallel to `moves`,
    whose velocities already include drift. Try holding until just before a
    hit, then turning; backtrack to earlier turns if that leaves no exit.
    Budget exhaustion can miss routes but never counts as survival.
    """
    # The step budget alone does not bound the projection or per-step
    # scans for an uncapped ring field or an unusually long custom walk.
    if len(boxes) + len(beams) > dodging.MAX_HAZARDS or horizon > 24:
        return ()
    starts = [i for i, (hit, _, _, _) in enumerate(ranked) if 1 < hit <= horizon]
    if not starts:
        return ()

    movement = snapshot.movement
    left, right = -movement.x_limit, movement.x_limit
    top, bottom = movement.top, movement.bottom
    x0, y0 = snapshot.player.x, snapshot.player.y
    min_dy = min(dy for _, _, dy in moves)
    max_dy = max(dy for _, _, dy in moves)
    reach_x = max(abs(dx) for _, dx, _ in moves)
    reach_y = max(abs(min_dy), abs(max_dy))
    low_y = min(max(y0 + min_dy, top), bottom)
    high_y = min(max(y0 + max_dy, top), bottom)
    # Roughly one padded bullet per column width. Overlap is inclusive;
    # the column only shortlists hazards, never rounds a player position.
    columns = (int(right - left) >> 4) + 1

    # Project once per absolute frame. A turn can revisit the same frame many
    # times, but neither the hazard clock nor the growth cap restarts there.
    layers = []
    for frame in range(2, horizon + 1):
        layer = [[] for _ in range(columns)]
        low_y = min(max(low_y + min_dy, top), bottom)
        high_y = min(max(high_y + max_dy, top), bottom)
        growth_frames = min(frame, dodging.GROWTH_FRAMES)
        for hx, hy, w, h, dx, dy, circular, growth in boxes:
            if growth:
                w = h = w + growth * growth_frames
            hx += dx * frame
            hy += dy * frame
            if low_y - hy > h + margin or hy - high_y > h + margin:
                continue
            radius_sq = w * w + margin * margin if circular else None
            hazard = (hx, hy, w + margin, h + margin, radius_sq)
            # Pad the broad phase against rounding at a column boundary.
            extent = w + margin + 1e-9
            start = max(0, int(hx - extent - left) >> 4)
            stop = min(columns, (int(hx + extent - left) >> 4) + 1)
            for column in range(start, stop):
                layer[column].append(hazard)
        layers.append(layer)

    # A key that failed on frame one can still be the only safe turn later.
    order = sorted(range(len(moves)), key=lambda i: ranked[i][:3], reverse=True)
    turns = [tuple(j for j in order if j != i) for i in range(len(moves))]
    paths = [(i, *other) for i, other in enumerate(turns)]
    dead: set[tuple[int, float, float]] = set()
    survivors = []
    budget = _STEP_BUDGET
    for index, first in enumerate(starts):
        # Stack depth is elapsed time. Reuse the straight walk's collision
        # checks, retaining each clipped position as an earlier branch point.
        key, vx, vy = moves[first]
        x, y = x0, y0
        stack = []
        for _ in range(1, ranked[first][0]):
            x = min(max(x + vx, left), right)
            y = min(max(y + vy, top), bottom)
            stack.append((x, y, iter(turns[first])))

        floor = budget - budget // (len(starts) - index)
        while stack and budget > floor:
            x, y, choices = stack[-1]
            step = next(choices, None)
            if step is None:
                # Only exhausted nodes can be shared across first actions.
                dead.add((len(stack), x, y))
                stack.pop()
                continue
            budget -= 1
            frame = len(stack) + 1
            _, vx, vy = moves[step]
            x += vx
            y += vy
            x = left if x < left else right if x > right else x
            y = top if y < top else bottom if y > bottom else y
            for hx, hy, w, h, radius_sq in layers[frame - 2][int(x - left) >> 4]:
                if (
                    abs(rx := x - hx) <= w and abs(ry := y - hy) <= h
                    and (radius_sq is None or rx * rx + ry * ry <= radius_sq)
                ):
                    # The whole next-step envelope may be buried in this
                    # hazard. Wall clipping can only shrink that envelope.
                    px, py, _ = stack[-1]
                    far_x = abs(px - hx) + reach_x
                    far_y = abs(py - hy) + reach_y
                    if (
                        far_x <= w and far_y <= h
                        and (radius_sq is None or far_x * far_x + far_y * far_y <= radius_sq)
                    ):
                        dead.add((len(stack), px, py))
                        stack.pop()
                    break
            else:
                for bx, by, ux, uy, length, width, speed in beams:
                    rx, ry = x - bx, y - by
                    if (
                        abs(rx * uy - ry * ux) <= width + margin
                        and -margin <= rx * ux + ry * uy - speed * frame <= length + margin
                    ):
                        break
                else:
                    if frame == horizon:
                        survivors.append(key)
                        break
                    if (frame, x, y) not in dead:
                        stack.append((x, y, iter(paths[step])))
    return tuple(survivors)
