"""Compact diagnostics for scripted play, separate from the training dataset."""

import argparse
import json
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from auto_th import Action, Frame, Observation

from .loop import EpisodeResult, Step
from .motion import STILL
from .policy import EvasivePolicy, Policy


def _state(view: Observation) -> dict[str, object]:
    inventory = view.inventory
    return {
        "x": view.player.x, "y": view.player.y, "score": view.score,
        "lives": inventory.lives, "power": inventory.power, "reserves": inventory.bomb_reserves,
        "bomb_ready": inventory.bomb_ready, "deathbomb": inventory.deathbomb_frames,
        "invulnerable": inventory.invulnerable_frames,
    }


class PlayTrace:
    """One row per completed decision. The caller owns the output stream."""

    def __init__(
        self, stream: TextIO, game: str, policy: Policy, *, snapshot_context: int | None = None,
    ) -> None:
        if snapshot_context is not None and not 0 <= snapshot_context <= 120:
            raise ValueError("snapshot context must be between 0 and 120 decisions")
        self.stream = stream
        self.snapshot_context = snapshot_context
        self._snapshots: deque[tuple[int, int, int, Observation, Observation]] = deque(
            maxlen=snapshot_context or 0,
        )
        self._remaining = 0
        self.evasive = policy if isinstance(policy, EvasivePolicy) else None
        self.frame = 0
        self.drifting = False
        self._write({
            "type": "run", "version": 2, "game": game, "policy": type(policy).__name__,
            "horizon": self.evasive.horizon if self.evasive else None,
            "snapshot_context": snapshot_context,
        })

    def _write(self, row: dict[str, object]) -> None:
        self.stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def record[F: Frame](self, step: Step[F]) -> None:
        before = step.observation.to_observation()
        after = step.next_observation.to_observation()
        old, new = before.inventory, after.inventory
        decision = self.evasive.last_decision if self.evasive else None
        bomb = self.evasive.bomb_status if self.evasive else None
        events = list(bomb.events) if bomb is not None else []
        if step.requested != step.action:
            events.append("action_changed")
        if step.requested & Action.BOMB:
            events.append("bomb_requested")
        if step.action & Action.BOMB:
            events.append("bomb_applied")
        if new.lives != old.lives:
            events.append("life_lost" if new.lives < old.lives else "life_gained")
        if new.deathbomb_frames and not old.deathbomb_frames:
            events.append("deathbomb_window")
        if new.power < old.power:
            events.append("power_drop")
        if step.frames != 1:
            events.append("frame_gap" if step.frames else "no_progress")
        if decision is not None:
            drifting = decision.drift != STILL
            if drifting != self.drifting:
                events.append("drift_start" if drifting else "drift_stop")
                self.drifting = drifting
        if step.terminated:
            events.append("terminated")
        self._write({
            "type": "step", "episode": step.episode, "step": step.index,
            "frame": self.frame, "frames": step.frames,
            "requested": step.requested.name, "applied": step.action.name,
            "before": _state(before), "after": _state(after),
            "bullets": len(before.enemy_bullets), "lasers": len(before.enemy_lasers),
            "enemies": len(before.enemies), "events": events,
            "decision": asdict(decision) if decision else None,
            "bomb": asdict(bomb) if bomb is not None else None,
            "timing": {
                "decision_seconds": step.decision_seconds,
                "transition_seconds": step.transition_seconds,
            },
        })
        if self.snapshot_context is not None:
            snapshot = (step.episode, step.index, self.frame, before, after)
            critical = bool(set(events) & {
                "bomb_requested", "bomb_retry", "bomb_confirmed", "bomb_unconfirmed",
                "bomb_ambiguous", "bomb_cancelled", "life_lost", "deathbomb_window", "terminated",
            })
            if critical:
                for previous in self._snapshots:
                    self._write_snapshot(previous)
                self._snapshots.clear()
                self._write_snapshot(snapshot)
                self._remaining = self.snapshot_context
            elif self._remaining:
                self._write_snapshot(snapshot)
                self._remaining -= 1
            else:
                self._snapshots.append(snapshot)
        self.frame += step.frames
        if events or step.index % 60 == 0:
            self.stream.flush()

    def _write_snapshot(self, sample: tuple[int, int, int, Observation, Observation]) -> None:
        episode, step, frame, before, after = sample
        self._write({
            "type": "snapshot", "episode": episode, "step": step, "frame": frame,
            "before": asdict(before), "after": asdict(after),
        })

    def finish(self, result: EpisodeResult) -> None:
        self._write({"type": "end", **asdict(result)})
        self.stream.flush()
        self.frame = 0
        self.drifting = False
        self._snapshots.clear()
        self._remaining = 0


def event_rows(stream: TextIO, event: str | None, context: int) -> Iterator[str]:
    """Stream overlapping windows once, without crossing episode boundaries."""
    previous: deque[str] = deque(maxlen=context)
    remaining = 0
    for line in stream:
        row = json.loads(line)
        if row["type"] == "snapshot":
            continue
        if row["type"] != "step":
            previous.clear()
            remaining = 0
            continue
        events = row["events"]
        matches = bool(events) if event is None else event in events
        if matches:
            yield from previous
            previous.clear()
            yield line
            remaining = context
        elif remaining:
            yield line
            remaining -= 1
        else:
            previous.append(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print scripted play events and nearby decisions as JSONL.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--event", help="match this event only (default: all events)")
    parser.add_argument("--context", type=int, default=0, help="decisions before and after each event")
    args = parser.parse_args(argv)
    if args.context < 0:
        parser.error("--context must be nonnegative")
    with args.path.open(encoding="utf-8") as stream:
        for line in event_rows(stream, args.event, args.context):
            print(line, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
