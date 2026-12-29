"""Bounded power-backed bomb delivery, independent of movement search.

Power is evidence of consumption, not an input acknowledgement or a measured
invulnerability timer. The short pulse/release limits below are conservative
controller choices awaiting live calibration, not TH10 mechanics.
"""

from dataclasses import dataclass

from auto_th import Action, Inventory, Observation


@dataclass(frozen=True, slots=True)
class BombStatus:
    state: str
    attempts: int
    age: int
    cooldown: int
    events: tuple[str, ...]


class PowerBombDelivery:
    """Try at most three pulses, stopping on consumption or ambiguous evidence.

    Each pulse spans at least two observed game frames, with two released frames
    between pulses. Neither clock progress nor a successful input write proves
    that the game sampled the pulse. Twelve decisions also bound stalled clocks.
    Exhaustion stays latched until the predictive request clears or a life changes.
    """

    def __init__(self, cooldown: int) -> None:
        self.protection_frames = cooldown
        self.reset()

    def reset(self) -> None:
        self.state = "idle"
        self.attempts = 0
        self.age = 0
        self.cooldown = 0
        self.events: tuple[str, ...] = ()
        self._previous: Inventory | None = None
        self._phase_frames = 0
        self._decisions = 0
        self._dirty = False

    @property
    def status(self) -> BombStatus:
        return BombStatus(self.state, self.attempts, self.age, self.cooldown, self.events)

    def observe(self, view: Observation, *, terminated: bool = False) -> None:
        old = self._previous
        self._previous = view.inventory
        active = self.state in ("press", "release")
        if terminated or (old is not None and view.inventory.lives != old.lives):
            if active:
                self.events += ("bomb_cancelled",)
            self.state = "idle"
            self.cooldown = 0
            self._dirty = False
            return
        if not self._dirty:
            return
        self._dirty = False
        if old is None or not active:
            return
        delta = old.power - view.inventory.power
        if abs(delta - 1.0) < 1e-6:
            self.state = "confirmed"
            self.cooldown = self.protection_frames
            self.events += ("bomb_confirmed",)
        elif abs(delta) > 1e-6:
            # A pickup can mask consumption. Do not retry into a possible
            # successful bomb, or label an unexplained resource change success.
            self.state = "ambiguous"
            self.cooldown = self.protection_frames
            self.events += ("bomb_ambiguous",)
        elif not view.inventory.can_request_bomb:
            self.state = "exhausted"
            self.events += ("bomb_unconfirmed",)
        elif self.age >= 12 or self._decisions >= 12:
            self.state = "exhausted"
            self.events += ("bomb_unconfirmed",)

    def select(self, requested: bool, view: Observation) -> bool:
        if self.cooldown:
            return False
        if self.state in ("confirmed", "ambiguous"):
            self.state = "idle"
        if self.state == "exhausted":
            if not requested:
                self.state = "idle"
            return False
        if not view.inventory.can_request_bomb:
            return False
        if self.state == "press":
            return self._phase_frames < 2
        if self.state == "release":
            return self._phase_frames >= 2 and self.attempts < 3
        return requested

    def elapse(self, frames: int) -> None:
        """Do not carry an unconfirmed pulse across an unobserved control gap."""
        self.cooldown = max(0, self.cooldown - frames)
        if frames and self.state in ("press", "release"):
            self.state = "exhausted"
            self.events = ("bomb_cancelled",)
            self._dirty = False

    def commit(self, action: Action, *, frames: int) -> None:
        self.events = ()
        self._dirty = True
        self.cooldown = max(0, self.cooldown - frames)
        pressed = bool(action & Action.BOMB)
        if pressed and not self.cooldown:
            if self.state not in ("press", "release"):
                self.attempts = 0
                self.age = 0
                self._decisions = 0
            if self.state != "press":
                self.attempts += 1
                self._phase_frames = 0
                self.events = ("bomb_pending" if self.attempts == 1 else "bomb_retry",)
            self.state = "press"
        elif self.state == "press":
            self.state = "release"
            self._phase_frames = 0
        if self.state in ("press", "release"):
            self.age += frames
            self._phase_frames += frames
            self._decisions += 1
