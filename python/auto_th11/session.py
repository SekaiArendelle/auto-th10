"""Read a consistent TH11 frame from a native session."""

from dataclasses import dataclass, field, replace

from auto_th import EnemyBullet, Observation
from . import _native
from .projection import _project, project
from .types import Beam, Bullet, Defense, Item, Snapshot, Status, Target


@dataclass(frozen=True, slots=True)
class _Pending:
    base: Snapshot
    rows: tuple[tuple[float, float, float, float, float, float, bool, int], ...]


@dataclass(frozen=True, slots=True)
class Frame:
    clock: int
    view: Observation
    stage: int
    raw: Snapshot | None = field(default=None, repr=False, compare=False)
    cleared: bool = False

    def __getattribute__(self, name: str) -> object:
        value = object.__getattribute__(self, name)
        # Keep raw a normal dataclass field for construction, replace and pickle.
        # Only recorders need the second set of per-bullet objects.
        if name == "raw" and isinstance(value, _Pending):
            value = replace(value.base, bullets=tuple(Bullet(*row) for row in value.rows))
            object.__setattr__(self, "raw", value)
        return value

    @property
    def score(self) -> int:
        return self.view.score

    def to_observation(self) -> Observation:
        return self.view


def status(session: _native.Session) -> Status:
    return Status(*session.status())


class _Loading(RuntimeError):
    pass


def _sample(session: _native.Session) -> tuple[Status, Frame]:
    for _ in range(4):
        before = status(session)
        if before.menu is None or (before.playing and before.clock == 0):
            raise _Loading("TH11 is not in a loaded stage")
        try:
            (score, power, maximum, unit, x, y, speed, focus, defense,
             targets, bullets, items, beams) = session.snapshot()
        except ReferenceError as error:
            # A manager vanished after the status poll. Other native errors
            # (including unsupported geometry) must still propagate.
            raise _Loading(str(error)) from error
        except OSError as error:
            # A sampled pointer may disappear during scene teardown. Only
            # reinterpret a partial copy with independent transition evidence.
            if getattr(error, "winerror", None) != 299:  # ERROR_PARTIAL_COPY
                raise
            try:
                after = status(session)
            except OSError:
                raise error
            if after.menu is None or after.stage != before.stage or (before.clock > 0 and after.clock == 0):
                raise _Loading("TH11 scene unloaded during snapshot") from error
            raise
        if status(session) == before:
            break
    else:
        raise RuntimeError("TH11 changed frames during every snapshot")
    raw = Snapshot(
        score, power, maximum, unit, x, y, speed, focus, Defense(*defense),
        tuple(Target(*row) for row in targets),
        (),
        tuple(Item(*row) for row in items),
        tuple(Beam(*row) for row in beams),
    )
    if not bullets:
        return before, Frame(before.clock, project(raw, before.lives), before.stage, raw, before.cleared)
    rows = tuple(bullets)
    projected = tuple(EnemyBullet(x, y, w, h, dx, dy, circle) for x, y, w, h, dx, dy, circle, _ in rows)
    frame = Frame(before.clock, _project(raw, before.lives, projected), before.stage, cleared=before.cleared)
    object.__setattr__(frame, "raw", _Pending(raw, rows))
    return before, frame


def snapshot(session: _native.Session) -> Frame:
    return _sample(session)[1]
