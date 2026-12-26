"""Original TH11 1.00a, windowed with keyboard polling."""

import time
from dataclasses import dataclass
from types import TracebackType
from typing import NamedTuple

from auto_th import (
    Action, ContactEnemy, EnemyBullet, EnemyLaser, Inventory, Movement, Observation, Pickup, PickupEffect, Point,
    Rect, Transition,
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
    if not (0 < unit <= maximum and 0 <= power <= maximum and speed > 0 and focus > 0):
        raise RuntimeError("Invalid TH11 player state")
    state, timer, invulnerability, active, blocked = defense
    # 0x431225: the rescue branch bypasses the normal dialogue gate, but
    # still requires an idle bomb manager and one unit of power.
    remaining = 8 - timer if state == 4 and 0 <= timer < 8 else 0
    ready = not active and (remaining > 0 or (state == 1 and not blocked))
    view = Observation(
        player=Point(x, y),
        inventory=Inventory(
            before.lives, power / unit, maximum / unit, power // unit,
            bomb_ready=ready, deathbomb_frames=remaining, invulnerable_frames=max(0, invulnerability),
        ),
        score=score * 10,
        enemies=tuple(Rect(*enemy) if len(enemy) == 4 else ContactEnemy(*enemy) for enemy in targets),
        enemy_bullets=tuple(EnemyBullet(*bullet) for bullet in bullets),
        enemy_lasers=tuple(EnemyLaser(*beam) for beam in beams),
        pickups=tuple(Pickup(px, py, _EFFECTS.get(kind, PickupEffect.NONE)) for px, py, kind in items),
        movement=Movement(speed / 128, focus / 128, 184, 32, 432),
    )
    return before, Frame(before.clock, view, before.stage)


def snapshot(session: _native.Session) -> Frame:
    return _sample(session)[1]


def _running_frame(session: _native.Session) -> Frame:
    state, frame = _sample(session)
    if not state.playing and state.lives >= 0:
        raise RuntimeError(f"Unexpected TH11 menu: {state}")
    return frame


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
        # Validate the actual sampled pause, not just the earlier poll.
        paused, _ = _sample(session)
        if not paused.resumable or not 1 <= paused.stage <= 7 or paused.clock < 0:
            raise RuntimeError(f"Unexpected TH11 startup state: {paused}")
        try:
            session.start()
            self._attached = True
            time.sleep(0.15)  # Let the background queue consume activation.
            self._toggle(resume=True)
            self._current = _running_frame(session)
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

    def _next_stage(self, stage: int, clock: int, state: Status) -> Frame:
        # The counter can reach zero before the stage number changes. Never
        # carry a held action across loading or auto-resume an unexpected menu.
        deadline = time.monotonic() + 10.0
        reset_seen = False
        while True:
            if not 1 <= stage < 6 or state.stage not in (stage, stage + 1):
                raise RuntimeError(f"Unexpected TH11 stage change: {stage} -> {state.stage}")
            if state.menu is not None and not state.playing:
                raise RuntimeError(f"Unexpected TH11 state during stage change: {state}")
            if state.playing and 0 < state.clock < clock:
                if state.stage == stage:
                    # Stage and clock are separate reads; confirm a regression.
                    if reset_seen:
                        raise RuntimeError(f"TH11 stage clock reset: {clock} -> {state.clock}")
                    reset_seen = True
                elif state.clock > _DEFERRED_SETUP_FRAME:
                    try:
                        current = _running_frame(self._session)
                    except _Loading:
                        pass  # Managers are still being installed.
                    else:
                        if current.stage != state.stage or current.clock < state.clock:
                            raise RuntimeError("TH11 stage changed while loading")
                        return current
            if time.monotonic() >= deadline:
                raise TimeoutError(f"TH11 stage transition timed out after frame {clock}: {state}")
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
            latest = previous.clock
            applied = Action.NONE
            if state.playing and state.stage == previous.stage and state.clock >= previous.clock:
                # Policy evaluation may have consumed frames before the key went down.
                latest = state.clock
                try:
                    session.set_input(action)
                    applied = action
                    while state.playing and state.stage == previous.stage and state.clock == latest:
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
            if state.menu is None or state.stage != previous.stage or state.clock < latest:
                current = self._next_stage(previous.stage, latest, state)
            else:
                # Loading may begin between the last poll and the snapshot.
                try:
                    current = _running_frame(session)
                except _Loading:
                    current = self._next_stage(previous.stage, state.clock, status(session))
                else:
                    if current.stage != previous.stage or current.clock < state.clock:
                        current = self._next_stage(previous.stage, state.clock, status(session))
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
