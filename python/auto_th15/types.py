"""Native TH15 laser records; widths here are not shared-policy widths."""

from typing import NamedTuple


class LaserRow(NamedTuple):
    x: float
    y: float
    width: float  # Current reduced collision full width.
    length: float
    angle: float
    id: int
    kind: int
    track: int
    age: int
    growth: float
    limit: float
    dx: float
    dy: float
    inset: float
    phase: int = 0
    timer: int = 0
    phase_time: float = 0.0
    warning: int = 0
    widening: int = 0
    active: int = 0
    fade: int = 0
    full_width: float = 0.0  # Native target, BEFORE reduction.
    raw_width: float = 0.0  # Native current visual width, BEFORE reduction.
    clock_rate: float = 0.0
