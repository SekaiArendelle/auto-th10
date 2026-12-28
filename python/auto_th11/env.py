import time
from types import TracebackType

from auto_th import Action, Transition
from . import _native
from .session import Frame, _Loading, _sample, status
from .types import Status

# TH11 1.00a update 0x420390 can defer scene setup until timer 0x1e,
# then reset the clock again (observed 30 -> 1 entering stage 4). A new
# stage number and live managers alone don't establish a playable frame.
_DEFERRED_SETUP_FRAME = 30


def _running_frame(session: _native.Session) -> Frame:
    state, frame = _sample(session)
    if not state.playing and state.lives >= 0 and not state.cleared:
        raise RuntimeError(f"Unexpected TH11 menu: {state}")
    return frame


class Th11Env:
    """One manually entered stage. Use from one thread, with the game unminimized."""

    def __init__(self) -> None:
        self._session = _native.Session()
        self._current: Frame | None = None
        self._closed = False
        self._attached = False
        self._detach_pending = False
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
        if self._closed or self._attached or self._detach_pending:
            raise RuntimeError("TH11 environment closed or already active")
        session = self._session
        if not status(session).resumable:
            raise RuntimeError("Pause TH11 on Return to Game before starting")
        # Validate the actual sampled pause, not just the earlier poll.
        paused, _ = _sample(session)
        if not paused.resumable or not 1 <= paused.stage <= 7 or paused.clock < 0:
            raise RuntimeError(f"Unexpected TH11 startup state: {paused}")
        try:
            # A failed start may leave a keyboard attachment if rollback fails.
            # Until setup succeeds, cleanup must detach without injecting keys.
            self._detach_pending = True
            session.start()
            self._attached = True
            self._detach_pending = False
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
        self._detach(pause=True)

    def _detach(self, *, pause: bool) -> None:
        previous = self._current
        self._current = None
        if self._detach_pending:
            self._session.stop()
            self._detach_pending = False
            self._attached = False
        elif self._attached:
            try:
                self._session.set_input(Action.NONE)
                if pause:
                    state = status(self._session)
                    # Loading can look like gameplay, but Escape cannot pause it.
                    if state.playing and state.clock > 0:
                        self._toggle(resume=False, previous=previous)
            finally:
                self._detach_pending = True
                self._attached = False
                self._session.stop()
                self._detach_pending = False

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

    def _finish_clear(self, previous: Frame, action: Action, current: Frame) -> Transition[Frame]:
        elapsed = max(0, current.clock - previous.clock)
        self.frames += elapsed
        self._detach(pause=False)
        return Transition(previous, action, current, elapsed, terminated=True, cleared=True)

    def step(self, action: Action) -> Transition[Frame]:
        previous = self._current
        if previous is None:
            raise RuntimeError("TH11 environment is not running")
        session = self._session
        try:
            if action & Action.ESCAPE:
                raise ValueError("Escape is reserved for environment control")
            started = time.monotonic()
            deadline = started + 30.0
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
                            raise TimeoutError(f"TH11 stage clock stalled for 30s: {state}")
                        # A focus change may disable polling during the hold. Retry only
                        # on a stalled clock, never toggle an unexpected pause menu.
                        if now >= refresh:
                            session.set_input(action)
                            refresh = now + 0.05
                        # A window drag can suspend the game loop without opening
                        # a menu. Keep this step pending; poll faster than one
                        # 60 Hz frame even when backing off during a long stall.
                        time.sleep(0.001 if now - started < 1.0 else 0.010)
                        state = status(session)
                finally:
                    session.set_input(Action.NONE)
            if state.cleared:
                # The clear flag and score precede scene teardown. If the
                # managers vanish while sampling, retain the last frame.
                try:
                    current = _running_frame(session) if state.menu is not None else previous
                except _Loading:
                    current = previous
                return self._finish_clear(previous, applied, current)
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
            if current.cleared:
                return self._finish_clear(previous, applied, current)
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
