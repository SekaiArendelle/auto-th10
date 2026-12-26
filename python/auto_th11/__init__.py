"""Original TH11 1.00a, windowed with keyboard polling."""

import time
from dataclasses import dataclass
from types import TracebackType
from typing import NamedTuple

from auto_th import (
    Action, EnemyBullet, EnemyLaser, Inventory, Movement, Observation, Pickup, PickupEffect, Point, Rect, Transition,
)
from . import _native


class Status(NamedTuple):
    clock: int
    menu: int | None
    cursor: int
    lives: int
    stage: int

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
    stage: int

    @property
    def score(self) -> int:
        return self.view.score

    def to_observation(self) -> Observation:
        return self.view


def status(session: _native.Session) -> Status:
    return Status(*session.status())


# TH11 1.00a update 0x420390 can defer scene setup until timer 0x1e,
# then reset the clock again (observed 30 -> 1 entering stage 4). A new
# stage number and live managers alone don't establish a playable frame.
_DEFERRED_SETUP_FRAME = 30


class _Loading(RuntimeError):
    pass


def snapshot(session: _native.Session) -> Frame:
    for _ in range(4):
        before = status(session)
        if before.menu is None or (before.playing and before.clock == 0):
            raise _Loading("TH11 is not in a loaded stage")
        try:
            score, power, maximum, unit, x, y, speed, focus, targets, bullets, items, beams = session.snapshot()
        except ReferenceError as error:
            # A manager vanished after the status poll. Other native errors
            # (including unsupported geometry) must still propagate.
            raise _Loading(str(error)) from error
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
        enemy_lasers=tuple(EnemyLaser(*beam) for beam in beams),
        pickups=tuple(Pickup(px, py, _EFFECTS.get(kind, PickupEffect.NONE)) for px, py, kind in items),
        movement=Movement(speed / 128, focus / 128, 184, 32, 432),
    )
    return Frame(before.clock, view, before.stage)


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

    def _toggle(self, *, resume: bool, previous: Frame | None = None) -> None:
        session = self._session
        state = status(session)
        if not resume:
            if state.clock == 0 or state.menu is None:
                return
            # Recheck just before Escape: loading can start during stop().
            if previous and state.stage == previous.stage + 1 and state.clock <= _DEFERRED_SETUP_FRAME:
                return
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
        except BaseException as error:
            self._stop_after_error(error)
            raise

    def _stop_after_error(self, error: BaseException) -> None:
        try:
            self.stop()
        except Exception as cleanup:
            error.add_note(f"TH11 cleanup also failed: {cleanup!r}")

    def stop(self) -> None:
        if self._closed:
            raise RuntimeError("TH11 environment closed")
        previous = self._current
        self._current = None
        if self._attached:
            try:
                self._session.set_input(Action.NONE)
                state = status(self._session)
                # Loading can look like gameplay, but Escape cannot pause it.
                if state.playing and state.clock > 0:
                    self._toggle(resume=False, previous=previous)
            finally:
                self._session.stop()
                self._attached = False

    def _next_stage(self, previous: Frame, state: Status) -> Frame:
        # The counter can reach zero before the stage number changes. Never
        # carry a held action across loading or auto-resume an unexpected menu.
        deadline = time.monotonic() + 10.0
        reset_seen = False
        while True:
            if not 1 <= previous.stage < 6 or state.stage not in (previous.stage, previous.stage + 1):
                raise RuntimeError(f"Unexpected TH11 stage change: {previous.stage} -> {state.stage}")
            if state.menu is not None and not state.playing:
                raise RuntimeError(f"Unexpected TH11 state during stage change: {state}")
            if state.playing and 0 < state.clock < previous.clock:
                if state.stage == previous.stage:
                    # Stage and clock are separate reads; confirm a regression.
                    if reset_seen:
                        raise RuntimeError(f"TH11 stage clock reset: {previous.clock} -> {state.clock}")
                    reset_seen = True
                elif state.clock > _DEFERRED_SETUP_FRAME:
                    try:
                        current = snapshot(self._session)
                    except _Loading:
                        pass  # Managers are still being installed.
                    else:
                        if current.stage != state.stage or current.clock < state.clock:
                            raise RuntimeError("TH11 stage changed while loading")
                        return current
            if time.monotonic() >= deadline:
                raise TimeoutError(f"TH11 stage transition timed out after frame {previous.clock}: {state}")
            time.sleep(0.003)
            state = status(self._session)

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
            applied = Action.NONE
            if state.playing and state.stage == previous.stage and state.clock >= previous.clock:
                # Policy evaluation may have consumed frames before the key went down.
                pressed_at = state.clock
                try:
                    session.set_input(action)
                    applied = action
                    while state.playing and state.stage == previous.stage and state.clock == pressed_at:
                        now = time.monotonic()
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
            if state.menu is None or state.stage != previous.stage or state.clock < previous.clock:
                current = self._next_stage(previous, state)
            else:
                # Loading may begin between the last poll and the snapshot.
                try:
                    current = snapshot(session)
                except _Loading:
                    current = self._next_stage(previous, status(session))
                else:
                    if current.stage != previous.stage or current.clock < previous.clock:
                        current = self._next_stage(previous, status(session))
            # Match TH10: loading time contributes no simulated frames.
            elapsed = current.clock if current.stage != previous.stage else current.clock - previous.clock
            self.frames += elapsed
            self._current = current
            ended = current.view.inventory.lives < 0
            if ended:
                self.stop()
            return Transition(previous, applied, current, elapsed, ended)
        except BaseException as error:
            self._stop_after_error(error)
            raise
