"""Estimate local player drift from committed input, not recommended input."""

import math
from dataclasses import dataclass

from auto_th import Action, Movement, Observation, Point


STILL = Point(0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _Axis:
    # An unconfirmed sample can seed a match, but cannot steer a walk.
    sample: float = 0.0
    drift: float = 0.0

    def update(self, residual: float) -> _Axis:
        # Ignore coordinate rounding. Require consistent direction and size
        # twice to keep a late input transition from steering the next walk.
        if abs(residual) < 0.1:
            return _Axis()
        if residual * self.sample <= 0 or abs(residual - self.sample) > max(0.25, abs(residual) * 0.5):
            return _Axis(residual)
        return _Axis(residual, (residual + (self.drift or self.sample)) / 2)


@dataclass(frozen=True, slots=True)
class _Sample:
    player: Point
    movement: Movement
    lives: int
    x: _Axis
    y: _Axis


class MotionObserver:
    """Preview against the last committed sample; repeated queries do not train it."""

    def __init__(self) -> None:
        self._previous: _Sample | None = None
        self._pending: _Sample | None = None
        self._input = STILL

    def preview(self, view: Observation, frames: int) -> Point:
        inventory = view.inventory
        self._pending = None
        if inventory.deathbomb_frames or inventory.invulnerable_frames:
            return STILL
        p, m = view.player, view.movement
        old = self._previous
        x = y = _Axis()
        # Elapsed game frames include time spent deciding before the key
        # went down. Multi-frame gaps do not tell us the input duration.
        if old and old.movement == m and old.lives == inventory.lives and frames == 1:
            dx = p.x - old.player.x - self._input.x
            dy = p.y - old.player.y - self._input.y
            # Discard teleports. A clipped endpoint only censors its own
            # axis: sliding along a wall still tells us about the other one.
            free_x = abs(p.x) < m.x_limit
            free_y = m.top < p.y < m.bottom
            if math.hypot(dx if free_x else 0, dy if free_y else 0) <= m.normal_speed:
                # Frozen input may be blocked. Only retain cancellation on
                # an axis where independent motion already established drift.
                if free_x and (p.x != old.player.x or old.x.drift):
                    x = old.x.update(dx)
                if free_y and (p.y != old.player.y or old.y.drift):
                    y = old.y.update(dy)
        self._pending = _Sample(p, m, inventory.lives, x, y)
        return Point(x.drift, y.drift) if x.drift or y.drift else STILL

    def commit(self, action: Action) -> None:
        sample, self._pending = self._pending, None
        self._previous = None
        if sample is None or action & (Action.BOMB | Action.ESCAPE):
            return
        x = bool(action & Action.RIGHT) - bool(action & Action.LEFT)
        y = bool(action & Action.DOWN) - bool(action & Action.UP)
        speed = sample.movement.focus_speed if action & Action.FOCUS else sample.movement.normal_speed
        if x and y:
            speed /= math.sqrt(2)
        self._input = Point(x * speed, y * speed)
        self._previous = sample
