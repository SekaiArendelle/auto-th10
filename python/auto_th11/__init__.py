"""Original TH11 1.00a, windowed with keyboard polling."""

import time
from dataclasses import dataclass
from types import TracebackType
from typing import NamedTuple

from auto_th import Action, EnemyBullet, Inventory, Movement, Observation, Pickup, PickupEffect, Point, Rect, Transition
from . import _native


class Status(NamedTuple):
    clock: int
    menu: int
    cursor: int
    lives: int

    @property
    def playing(self) -> bool:
        return self.menu == 0 and self.lives >= 0

    @property
    def resumable(self) -> bool:
        return self.menu == 3 and self.cursor == 0 and self.lives >= 0


_EFFECTS = {
    1: PickupEffect.POWER | PickupEffect.BOMB_RESERVE,
    2: PickupEffect.SCORE,
    3: PickupEffect.SPECIAL,
}


@dataclass(frozen=True, slots=True)
class Frame:
    clock: int
    view: Observation

    @property
    def score(self) -> int:
        return self.view.score

    def to_observation(self) -> Observation:
        return self.view


def status(session: _native.Session) -> Status:
    return Status(*session.status())


def snapshot(session: _native.Session) -> Frame:
    for _ in range(4):
        before = status(session)
        score, power, maximum, unit, x, y, speed, focus, targets, bullets, items = session.snapshot()
        if status(session) == before:
            break
    else:
        raise RuntimeError("TH11 changed frames during every snapshot")
    if not (0 < unit <= maximum and 0 <= power <= maximum and speed > 0 and focus > 0):
        raise RuntimeError("Invalid TH11 player state")
    view = Observation(
        player=Point(x, y),
        inventory=Inventory(before.lives, power / unit, maximum / unit, power // unit),
        score=score * 10,
        enemies=tuple(Rect(*enemy) for enemy in targets),
        enemy_bullets=tuple(EnemyBullet(*bullet) for bullet in bullets),
        enemy_lasers=(),
        pickups=tuple(Pickup(px, py, _EFFECTS.get(kind, PickupEffect.NONE)) for px, py, kind in items),
        movement=Movement(speed / 128, focus / 128, 184, 32, 432),
    )
    return Frame(before.clock, view)


class Th11Env:
    """One manually entered stage. Use from one thread, with the game unminimized."""

    def __init__(self) -> None:
        self._session = _native.Session()
        self._current: Frame | None = None
        self._closed = False
        self._attached = False
        self.frames = 0

    def __enter__(self) -> Th11Env:
        if self._closed:
            raise RuntimeError("TH11 environment closed")
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            try:
                self.stop()
            finally:
                self._session.close()
                self._closed = True

    def _toggle(self, *, resume: bool) -> None:
        session = self._session
        state = status(session)
        if not (state.resumable if resume else state.playing):
            raise RuntimeError(f"Unexpected TH11 pause state: {state}")
        try:
            session.set_input(Action.ESCAPE)
            time.sleep(0.075)
        finally:
            session.set_input(Action.NONE)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            state = status(session)
            if state.playing if resume else state.resumable:
                return
            time.sleep(0.003)
        raise TimeoutError(f"TH11 did not change pause state: {state}")

    def reset(self) -> Frame:
        if self._closed or self._attached:
            raise RuntimeError("TH11 environment closed or already active")
        session = self._session
        if not status(session).resumable:
            raise RuntimeError("Pause TH11 on Return to Game before starting")
        snapshot(session)  # Fail before resuming on unsupported geometry.
        try:
            session.start()
            self._attached = True
            time.sleep(0.15)  # Let the background queue consume activation.
            self._toggle(resume=True)
            self._current = snapshot(session)
            self.frames = 0
            return self._current
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self._closed:
            raise RuntimeError("TH11 environment closed")
        self._current = None
        if self._attached:
            try:
                self._session.set_input(Action.NONE)
                if status(self._session).playing:
                    self._toggle(resume=False)
            finally:
                self._session.stop()
                self._attached = False

    def step(self, action: Action) -> Transition[Frame]:
        previous = self._current
        if previous is None:
            raise RuntimeError("TH11 environment is not running")
        session = self._session
        try:
            if action & Action.ESCAPE:
                raise ValueError("Escape is reserved for environment control")
            started = time.monotonic()
            deadline = started + 1.0
            refresh = started + 0.05
            state = status(session)
            if state.clock < previous.clock:
                raise RuntimeError("TH11 stage changed")
            if state.playing:
                # Policy evaluation may have consumed frames before the key went down.
                pressed_at = state.clock
                try:
                    session.set_input(action)
                    while state.playing and state.clock <= pressed_at:
                        now = time.monotonic()
                        if state.clock < pressed_at:
                            raise RuntimeError(f"TH11 stage clock reset: {pressed_at} -> {state.clock}")
                        if now >= deadline:
                            raise TimeoutError(f"TH11 stage clock stalled for 1s: {state}")
                        # A focus change may disable polling during the hold. Retry only
                        # on a stalled clock, never toggle an unexpected pause menu.
                        if now >= refresh:
                            session.set_input(action)
                            refresh = now + 0.05
                        time.sleep(0.001)
                        state = status(session)
                finally:
                    session.set_input(Action.NONE)
            if state.menu and state.lives >= 0:
                raise RuntimeError(f"Unexpected TH11 menu: {state}")
            current = snapshot(session)
            elapsed = current.clock - previous.clock
            if elapsed < 0:
                raise RuntimeError("TH11 stage changed")
            self.frames += elapsed
            self._current = current
            ended = current.view.inventory.lives < 0
            if ended:
                self.stop()
            return Transition(previous, action, current, elapsed, ended)
        except BaseException:
            self.stop()
            raise
