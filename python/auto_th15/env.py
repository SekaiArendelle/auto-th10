"""Drive one manually started TH15 Pointdevice attempt in the background."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import TracebackType

from auto_th import Action, Transition

from . import _native
from .session import Frame, SceneChanged, Status, sample, status


class Th15Env:
    def __init__(self) -> None:
        self._session = _native.Session()
        self._current: Frame | None = None
        self._stage: int | None = None
        self._attached = False
        self._closed = False
        self.frames = 0

    def __enter__(self) -> Th15Env:
        if self._closed:
            raise RuntimeError("TH15 environment closed")
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except Exception as cleanup:
                exc.add_note(f"TH15 close also failed: {cleanup!r}")

    def close(self) -> None:
        if not self._closed:
            try:
                self.stop()
            finally:
                self._session.close()
                self._closed = True

    @contextmanager
    def _held(self, action: Action) -> Iterator[None]:
        try:
            self._session.set_input(action)
            yield
        except BaseException as error:
            try:
                self._session.set_input(Action.NONE)
            except Exception as cleanup:
                error.add_note(f"TH15 key release also failed: {cleanup!r}")
            raise
        else:
            self._session.set_input(Action.NONE)

    def _tap(self, action: Action) -> None:
        with self._held(action):
            time.sleep(0.075)

    def _pause(self, initial: Status) -> None:
        deadline = time.monotonic() + 1.5
        state = initial
        while time.monotonic() < deadline:
            state = status(self._session)
            if state.stage != initial.stage or state.clock < initial.clock or not state.supported:
                break
            if state.resumable or state.failed:
                return
            if not state.playing:
                break
            self._tap(Action.ESCAPE)
            wait_until = min(deadline, time.monotonic() + 0.225)
            while time.monotonic() < wait_until:
                state = status(self._session)
                if state.stage != initial.stage or state.clock < initial.clock or not state.supported:
                    raise RuntimeError(f"TH15 changed scene while pausing: {state}")
                if state.resumable or state.failed:
                    return
                time.sleep(0.003)
        raise TimeoutError(f"TH15 did not pause: {state}")

    def reset(self) -> Frame:
        if self._closed or self._attached:
            raise RuntimeError("TH15 environment closed or already active")
        initial = status(self._session)
        if not initial.resumable:
            raise RuntimeError(
                f"Pause TH15 Pointdevice (Easy-Lunatic) on Return to Game before starting: {initial}"
            )
        try:
            self._session.start()
            self._attached = True
            if status(self._session) != initial:
                raise RuntimeError("TH15 pause changed during keyboard attachment")
            self._stage = initial.stage
            self._tap(Action.SHOOT)
            deadline = time.monotonic() + 1.5
            state = initial
            while time.monotonic() < deadline:
                state = status(self._session)
                if state.stage != initial.stage or not state.supported or state.clock < initial.clock:
                    break
                if state.failed or (state.playing and state.clock > initial.clock):
                    current = sample(self._session)
                    if (current.state.playing or current.state.failed) and current.state.stage == initial.stage:
                        self._current = current
                        self.frames = 0
                        return current
                    break
                # After Z, TH15 briefly reports pause page 16 before the
                # stage clock starts. During that transition send no keys.
                if not (state.resumable or state.playing or (state.menu, state.page) == (1, 16)):
                    break
                time.sleep(0.003)
            raise RuntimeError(f"TH15 did not resume into gameplay: {state}")
        except BaseException as error:
            self._stop_after_error(error)
            raise

    def _stop_after_error(self, error: BaseException) -> None:
        try:
            self.stop()
        except Exception as cleanup:
            error.add_note(f"TH15 cleanup also failed: {cleanup!r}")

    def stop(self) -> None:
        if self._closed:
            raise RuntimeError("TH15 environment closed")
        self._current = None
        try:
            if self._attached:
                self._session.set_input(Action.NONE)
                state = status(self._session)
                if state.stage == self._stage:
                    if (state.menu, state.page) == (1, 16):
                        # An interrupted resume may still be completing.
                        deadline = time.monotonic() + 1.5
                        while (state.menu, state.page) == (1, 16) and time.monotonic() < deadline:
                            time.sleep(0.003)
                            state = status(self._session)
                    if state.playing and state.stage == self._stage:
                        self._pause(state)
        finally:
            self._attached = False
            self._stage = None
            self._session.stop()

    @staticmethod
    def _loading(previous: Status, state: Status) -> bool:
        # The stage number can settle before the clock resets. Polling can
        # miss zero entirely; a backwards gameplay clock also signals loading.
        return state.stage == previous.stage + 1 or (
            state.stage == previous.stage and state.menu == 0
            and (state.clock == 0 or 0 < state.clock < previous.clock)
        )

    def _after_loading(self, previous: Status, state: Status) -> Frame:
        deadline = time.monotonic() + 5.0
        stage = state.stage
        reset_seen = False
        while time.monotonic() < deadline:
            if (not stage <= state.stage <= min(previous.stage + 1, 6)
                    or state.difficulty != previous.difficulty or state.mode != previous.mode):
                break
            # A zero from the old stage doesn't rule out seeing its clock
            # again alongside the new stage number.
            if state.stage != stage:
                stage = state.stage
                reset_seen = False
            # Keep the reset evidence across manager retries: a short new
            # clock can catch up to the previous value before sampling works.
            if state.clock == 0 or (state.playing and state.clock < previous.clock):
                reset_seen = True
            if state.loaded and state.menu != 0 and not state.failed:
                break
            if state.failed or (state.playing and reset_seen):
                self._stage = stage
                try:
                    current = sample(self._session)
                except SceneChanged as change:
                    state = change.state
                    continue
                except ReferenceError:
                    # Status needs only menu and player; the other snapshot
                    # managers may still be loading. Recheck before retrying.
                    pass
                else:
                    # Another reset can occur between status() and sample().
                    # Revalidate it with input released, under the same deadline.
                    if self._loading(state, current.state):
                        state = current.state
                        continue
                    if (current.state.stage == stage and current.state.clock >= state.clock
                            and (current.state.playing or current.state.failed)):
                        return current
                    break
            time.sleep(0.003)
            state = status(self._session)
        raise RuntimeError(f"TH15 did not reach stable gameplay after loading: {state}")

    def step(self, action: Action) -> Transition[Frame]:
        previous = self._current
        if previous is None:
            raise RuntimeError("TH15 environment is not running")
        try:
            if int(action) & ~0x7f:
                raise ValueError("Invalid TH15 gameplay action")
            state = status(self._session)
            applied = Action.NONE
            if state.playing and state.stage == previous.state.stage and state.clock >= previous.state.clock:
                latest = state.clock
                deadline = time.monotonic() + 2.0
                with self._held(action):
                    applied = action
                    while state.playing and state.stage == previous.state.stage and state.clock == latest:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"TH15 stage clock stalled: {state}")
                        time.sleep(0.001)
                        state = status(self._session)
            if not self._loading(previous.state, state):
                try:
                    current = sample(self._session)
                except (ReferenceError, SceneChanged) as change:
                    state = change.state if isinstance(change, SceneChanged) else status(self._session)
                    if not self._loading(previous.state, state):
                        raise
                else:
                    state = current.state
            if self._loading(previous.state, state):
                current = self._after_loading(previous.state, state)
                state = current.state
                # Only the new stage's clock is measurable across loading.
                elapsed = state.clock
            elif (state.stage == previous.state.stage and state.clock >= previous.state.clock
                  and (state.playing or state.failed)):
                elapsed = state.clock - previous.state.clock
            else:
                raise RuntimeError(f"Unexpected TH15 scene during evaluation: {state}")
            self.frames += elapsed
            self._current = current
            if state.failed:
                # End the attempted run; never confirm the chapter-retry menu.
                self.stop()
            return Transition(previous, applied, current, elapsed, terminated=state.failed)
        except BaseException as error:
            self._stop_after_error(error)
            raise
