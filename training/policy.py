"""Policies: the boundary shared by scripted and learned players.

A policy is handed an Observation and returns the action to hold for the next
frame. The scripted policies here are the baseline for a memory-backed learned
policy, and because both sit behind this boundary, nothing below it has to know
which kind is running.

`EvasivePolicy` is the one worth reading: it searches the moves the game accepts
instead of reacting to the nearest bullet, and the arithmetic it does that with
lives in `dodging.py`, next to the reference each number came from.
"""

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from auto_th import Action, EnemyLaser, Movement, Observation, Point, Rect

from . import dodging, enclosure
from .bombing import BombStatus, PowerBombDelivery
from .motion import STILL, MotionObserver
from .shooting import shoot_action
from .turns import edge_choice, turn_survivors


def _endpoint_boxes(boxes: Sequence[dodging.Box], elapsed: int) -> Sequence[dodging.Box]:
    """Advance walk-origin boxes for scoring only, never for collision walks.

    Keep velocity for incoming-course scoring; consume growth here so this
    projected geometry cannot accidentally grow a second time.
    """
    if not elapsed:
        return boxes
    growth_frames = min(elapsed, dodging.GROWTH_FRAMES)
    return tuple(
        (hx + dx * elapsed, hy + dy * elapsed,
         w + growth * growth_frames, (w if growth else h) + growth * growth_frames,
         dx, dy, circular, 0.0)
        for hx, hy, w, h, dx, dy, circular, growth in boxes
    )


class Policy(Protocol):
    """Decides the action to hold until the next decision."""

    def decide(self, observation: Observation) -> Action:
        """Returns the keys to hold for the next frame."""


class FixedPolicy:
    """Repeats a fixed sequence of actions, ignoring the observation.

    It exists to prove the loop end to end: it reads nothing, so whatever it
    scores comes from the rest of the pipeline. It is also the shape a replay of
    recorded actions would take.
    """

    def __init__(self, actions: Sequence[Action] = (Action.SHOOT,), *, frames_per_action: int = 30) -> None:
        if not actions:
            raise ValueError("actions must not be empty")
        if frames_per_action < 1:
            raise ValueError("frames_per_action must be positive")
        self.actions = tuple(actions)
        self.frames_per_action = frames_per_action
        self._decisions = 0

    def decide(self, observation: Observation) -> Action:
        index = (self._decisions // self.frames_per_action) % len(self.actions)
        self._decisions += 1
        return self.actions[index]


class RandomPolicy:
    """Holds a random combination drawn from `choices`, for smoke tests.

    It exercises the input path without pretending to play, which makes it the
    quickest way to check that keys reach the game at all.
    """

    def __init__(
        self,
        choices: Sequence[Action] = (Action.NONE, Action.LEFT, Action.RIGHT, Action.SHOOT),
        *,
        seed: int | None = None,
    ) -> None:
        if not choices:
            raise ValueError("choices must not be empty")
        self.choices = tuple(choices)
        self._random = random.Random(seed)

    def decide(self, observation: Observation) -> Action:
        return self._random.choice(self.choices)


@dataclass(frozen=True, slots=True)
class Decision:
    """Search evidence for the latest recommendation, before input is committed."""

    drift: Point
    cooldown: int
    bomb_reason: str | None
    first_hit: int | None = None
    brake_after: int | None = None
    ring_target: Point | None = None
    margin: float | None = None
    boxes: int | None = None
    alternatives: int | None = None
    turned: bool = False


class EvasivePolicy:
    """A hand-written survival policy: look ahead, then stand where it is best.

    Every frame it tries each key combination the game accepts - the eight
    directions, each at focus speed and at full speed, plus standing still (once,
    since holding focus while going nowhere moves nobody) - walks each one
    `horizon` frames into the future past the bullets, lasers and enemies it can
    see, and drops the ones that get hit. What survives is ranked by how good the
    spot it ends on is: low on the field and centred is safe, lined up under an
    enemy is where the shots land, near a resource point is worth the risk. Only
    when nothing survives - every candidate is hit within `bomb_frames` - and
    the inventory allows a bomb request does it spend a bomb, and then it leaves
    the bomb key alone for `bomb_cooldown_frames` frames.

    The shape is TH10AI's `GameManager`, which searches the same moves with a BFS
    over a value map. Two things are deliberately different. The value is read
    once per move, at the position it ends on, rather than at every state the
    search passes through: that is what keeps the search cheap enough for Python
    to run every frame, and with a horizon long enough to see a bullet coming it
    gives up little. And the bomb is held back by a frame counter instead of by
    the invulnerability the game would report, because the snapshot carries no
    such flag yet.

    With ``confirm_power_bombs``, a request instead starts bounded delivery:
    power evidence starts the estimated cooldown, while an unconfirmed request
    can be retried. This changes bomb delivery, not movement scoring. The fixed
    pulse limits are controller heuristics in ``bombing.py``, not game mechanics.

    It is still deliberately simple: it is the deterministic baseline that
    plays a real stage, so a model has something to beat, and it should be tunable
    against one.
    """

    def __init__(
        self,
        *,
        horizon: int = 12,
        focus: bool = True,
        scan_radius: float | None = None,
        max_hazards: int | None = dodging.MAX_HAZARDS,
        margin: float = dodging.COLLISION_MARGIN,
        bullet_lead: float = dodging.BULLET_LEAD,
        bomb_frames: int = dodging.BOMB_FRAMES,
        bomb_cooldown_frames: int = dodging.BOMB_COOLDOWN_FRAMES,
        position_weight: float = 80.0,
        aim_weight: float = 80.0,
        resource_weight: float = 180.0,
        threat_weight: float = 80.0,
        incoming_weight: float = 70.0,
        confirm_power_bombs: bool = False,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if bomb_frames < 0:
            raise ValueError("bomb_frames must not be negative")
        if bomb_cooldown_frames < 0:
            raise ValueError("bomb_cooldown_frames must not be negative")
        if max_hazards is not None and max_hazards < 1:
            raise ValueError("max_hazards must be positive")
        self.horizon = horizon
        self.focus = focus
        self.scan_radius = scan_radius
        self.max_hazards = max_hazards
        self.margin = margin
        self.bullet_lead = bullet_lead
        self.bomb_frames = bomb_frames
        self.bomb_cooldown_frames = bomb_cooldown_frames
        self.position_weight = position_weight
        self.aim_weight = aim_weight
        self.resource_weight = resource_weight
        self.threat_weight = threat_weight
        self.incoming_weight = incoming_weight
        self.trace_decisions = False
        self._bomb_delivery = PowerBombDelivery(bomb_cooldown_frames) if confirm_power_bombs else None
        self._movement: Movement | None = None
        self._moves: tuple[tuple[Action, float, float], ...] = ()
        self.reset()

    def reset(self) -> None:
        """Forget decision state before starting an independent trajectory."""
        self._cooldown = 0
        if self._bomb_delivery is not None:
            self._bomb_delivery.reset()
        self._lives = 0
        self.last_decision: Decision | None = None
        self._observer = MotionObserver()
        self._drift = STILL
        self._decisions = 0
        self._previous: tuple[EnemyLaser, ...] = ()
        self._pending: tuple[EnemyLaser, ...] = ()
        self._bodies: tuple[Rect, ...] = ()
        self._pending_bodies: tuple[Rect, ...] = ()
        self._elapsed = 0

    @property
    def bomb_status(self) -> BombStatus | None:
        return self._bomb_delivery.status if self._bomb_delivery is not None else None

    def observe_result(self, observation: Observation, *, terminated: bool = False) -> None:
        """Observe bomb evidence after committed input, before trace callbacks."""
        if self._bomb_delivery is not None:
            self._bomb_delivery.observe(observation, terminated=terminated)
            self._cooldown = self._bomb_delivery.cooldown

    def decide(self, observation: Observation) -> Action:
        """Recommend and commit the action this policy will execute."""
        action = self.recommend(observation)
        self.commit(action)
        return action

    def recommend(self, observation: Observation) -> Action:
        """Return an action without assuming that the caller executed it.

        A DAgger teacher queries a counterfactual action while the learned policy
        remains in control. Advancing the cooldown here would treat an ignored
        bomb recommendation as a real bomb, so state advances separately through
        commit(). Ordinary decide() pairs the two calls immediately.
        """
        action, _ = self.recommend_with_alternatives(observation)
        return action

    def recommend_with_alternatives(
        self, observation: Observation
    ) -> tuple[Action, tuple[Action, ...]]:
        """Return the best action and every movement that avoids an earlier hit."""
        snapshot = observation
        self.observe_result(snapshot)
        if snapshot.movement != self._movement:
            self._movement = snapshot.movement
            self._moves = dodging.moves(focus=self.focus, movement=self._movement)
        self._forget_an_old_cooldown(snapshot)
        decision = self._decisions + 1
        self._pending = snapshot.enemy_lasers
        self._pending_bodies = snapshot.enemies
        self._drift = self._observer.preview(snapshot, self._elapsed)
        self.last_decision = None
        if snapshot.inventory.deathbomb_frames > 0 and snapshot.inventory.can_request_bomb:
            # A confirmed rescue window outranks both route search and the
            # estimated cooldown from an earlier, possibly missed, request.
            rescue = shoot_action(snapshot, decision) | Action.BOMB
            if self.trace_decisions:
                self.last_decision = Decision(self._drift, self._cooldown, "deathbomb")
            return rescue, (rescue,)
        target = dodging.ring_target(snapshot, self.horizon)
        radius = self.scan_radius if target is None else math.inf
        bodies = dodging.body_boxes(
            snapshot, self._bodies, self._elapsed, radius=radius, horizon=self.horizon,
            drift=self._drift,
        )
        boxes = dodging.boxes_from(
            snapshot,
            lead=self.bullet_lead,
            # Ring forecasts can see fast bullets beyond the ordinary scan.
            radius=radius,
            bodies=bodies,
            drift=self._drift,
            limit=self.max_hazards if target is None else None,
            include_lasers=False,
            horizon=self.horizon,
        )
        forecast = ()
        if target is not None:
            speed = math.hypot(self._drift.x, self._drift.y)
            forecast = dodging.ring_forecast(
                snapshot.player, boxes, self.horizon, self.margin, movement=snapshot.movement,
                drift_speed=speed,
            )
            # The nearest bullets can all belong to one arc. Keep every arc
            # within reach of either the player or the moving bullets.
            reach = (snapshot.movement.normal_speed + speed) * self.horizon + self.margin
            growth_frames = min(self.horizon, dodging.GROWTH_FRAMES)
            boxes = tuple(
                box for box in boxes
                if abs(box[0] - snapshot.player.x) <= (
                    reach + box[2] + abs(box[4]) * self.horizon + box[7] * growth_frames
                ) and abs(box[1] - snapshot.player.y) <= (
                    reach + box[3] + abs(box[5]) * self.horizon + box[7] * growth_frames
                )
            )
        margin = self.margin
        frames, action, alternatives, brake, turned = self._escape(snapshot, boxes, margin, target, forecast)
        # Without a bomb available, a route that grazes the safety buffer is
        # preferable to being pinned against a wall. Never suppress a bomb
        # or relax a margin the caller already set tighter than this.
        # Only thin the buffer for bullet-only walks. Check the selected
        # geometry rather than centre distance: bodies can reach into the scan.
        if (
            frames <= self.horizon
            and not snapshot.inventory.can_request_bomb
            and self.margin > 2.0
            and not any(beam.active or (beam.schedule and beam.schedule.start <= self.horizon)
                        for beam in snapshot.enemy_lasers)
            and not any(body in boxes for body in bodies)
        ):
            tighter = self._escape(snapshot, boxes, 2.0, target, forecast)
            if tighter[0] > frames:
                frames, action, alternatives, brake, turned = tighter
                margin = 2.0

        common = shoot_action(snapshot, decision)
        if (
            frames <= self.bomb_frames
            and (snapshot.inventory.invulnerable_frames or 0) <= self.bomb_frames
            and self._cooldown == 0
            and snapshot.inventory.can_request_bomb
        ):
            common |= Action.BOMB
        if self._bomb_delivery is not None:
            requested = bool(common & Action.BOMB)
            if self._bomb_delivery.select(requested, snapshot):
                common |= Action.BOMB
            else:
                common &= ~Action.BOMB
        if self.trace_decisions:
            bomb_reason = None
            if common & Action.BOMB:
                bomb_reason = (
                    "delivery" if self._bomb_delivery is not None
                    and self._bomb_delivery.state in ("press", "release") else "predictive"
                )
            self.last_decision = Decision(
                self._drift, self._cooldown, bomb_reason,
                first_hit=frames if frames <= self.horizon else None, brake_after=brake,
                ring_target=target, margin=margin, boxes=len(boxes), alternatives=len(alternatives),
                turned=turned,
            )
        return (
            action | common,
            tuple(key | common for key in alternatives),
        )

    def _escape(
        self, snapshot: Observation, boxes: Sequence[dodging.Box], margin: float,
        target: Point | None, forecast: Sequence[dodging.Box],
    ) -> tuple[int, Action, tuple[Action, ...], int | None, bool]:
        """Rank movement independently of shooting and bomb availability."""
        x, y = snapshot.player.x, snapshot.player.y
        beams = ()
        if snapshot.enemy_lasers:
            beams = dodging.laser_paths(
                snapshot, self._previous, self._elapsed, self.horizon, margin,
                drift_speed=math.hypot(self._drift.x, self._drift.y),
            )

        lanes = dodging.aim_lanes(snapshot, self.horizon) if target is None else ()

        # survival returns the hit-frame position on failure, or the horizon
        # position on success (whose frame sentinel is horizon + 1). Reuse each
        # scoring-only projection across candidates ending at the same time.
        endpoints: dict[int, Sequence[dodging.Box]] = {}

        def score(end_x: float, end_y: float, elapsed: int) -> float:
            if target is not None:
                distance = math.hypot(target.x - end_x, target.y - end_y)
                return dodging.ring_clearance(end_x, end_y, forecast) - distance
            if elapsed not in endpoints:
                endpoints[elapsed] = _endpoint_boxes(boxes, elapsed)
            value = self._value(end_x, end_y, snapshot, endpoints[elapsed], lanes)
            if boxes or beams:
                value -= self.position_weight * dodging.wall_cost(end_x, end_y, snapshot.movement)
            return value

        moves = self._moves
        drift = self._drift
        if drift != STILL:
            moves = tuple((key, vx + drift.x, vy + drift.y) for key, vx, vy in moves)
        shells = ()
        full_boxes = ()
        if (target is None and self.bullet_lead == dodging.BULLET_LEAD
                and self.horizon <= 24
                and len(snapshot.enemy_bullets) + len(snapshot.enemies) + len(snapshot.enemy_lasers) <= 64):
            shells = enclosure.detect_shells(
                snapshot.enemy_bullets, snapshot.player, horizon=self.horizon, margin=margin,
            )
            if shells:
                full_bodies = dodging.body_boxes(
                    snapshot, self._bodies, self._elapsed, radius=math.inf,
                    horizon=self.horizon, drift=drift,
                )
                full_boxes = dodging.boxes_from(
                    snapshot, radius=math.inf, limit=None, include_lasers=False,
                    lead=self.bullet_lead, horizon=self.horizon, bodies=full_bodies, drift=drift,
                )
        if shells:
            certificates = enclosure.certified_routes(
                snapshot.player, snapshot.movement, moves, full_boxes, beams, shells,
                horizon=self.horizon, margin=margin,
            )
            if certificates:
                if certificates[0].turn_after is not None:
                    key = certificates[0].action
                    return self.horizon + 1, key, (key,), None, True
                witnesses = [
                    (self.horizon + 1, score(c.x, c.y, self.horizon),
                     bool(c.action & Action.FOCUS), c.action)
                    for c in certificates
                ]
                keys = {c.action for c in certificates}
                witness_moves = tuple(move for move in moves if move[0] in keys)
                key = edge_choice(
                    snapshot, witnesses, witness_moves, boxes, self._previous, self._elapsed,
                    self.horizon, margin, drift,
                )
                return self.horizon + 1, key, tuple(c.action for c in certificates), None, False
        ranked = []
        for action, step_x, step_y in moves:
            frames, end_x, end_y = dodging.survival(
                x,
                y,
                step_x,
                step_y,
                boxes,
                horizon=self.horizon,
                margin=margin,
                beams=beams,
                movement=snapshot.movement,
            )
            # A failed walk cannot win against a survivor. Keep its ordinary
            # tangent tie-break without evaluating distant arcs.
            if frames <= self.horizon and target is not None:
                value = -math.hypot(target.x - end_x, target.y - end_y)
            else:
                value = score(end_x, end_y, min(frames, self.horizon))
            ranked.append((frames, value, bool(action & Action.FOCUS), action))

        # While any move survives the whole walk, the surviving ones are the
        # only candidates: they all last, so what is left to choose between is
        # where they end up - which is the reference's rule, and it is what keeps
        # the policy from running to the bottom of the field to outlast a bullet
        # that is falling at the same speed. Staying alive longer only decides
        # between moves when none of them survives.
        survivors = [move for move in ranked if move[0] > self.horizon]
        # Reconsider shorter prefixes on each decision so the previous
        # four-frame sidestep can still brake after three more frames.
        brake_after = None
        for brake in range(min(4, self.horizon - 1), 0, -1):
            if survivors:
                break
            later = tuple(
                (hx + brake * dx, hy + brake * dy, w, h, dx, dy, circular, growth)
                for hx, hy, w, h, dx, dy, circular, growth in boxes
            )
            remaining = self.horizon - brake
            for (first_hit, _, focused, key), (_, vx, vy) in zip(ranked, moves):
                if first_hit <= brake:
                    continue
                _, stop_x, stop_y = dodging.survival(
                    x, y, vx, vy, (), horizon=brake, movement=snapshot.movement,
                )
                # Releasing the keys stops input, not environmental drift.
                hit, end_x, end_y = dodging.survival(
                    stop_x, stop_y, drift.x, drift.y, later,
                    horizon=remaining, margin=margin, beams=beams, elapsed=brake,
                    movement=snapshot.movement,
                )
                if hit > remaining:
                    value = score(end_x, end_y, self.horizon)
                    brake_after = brake
                    survivors.append((self.horizon + 1, value, focused, key))
        if survivors:
            frames = self.horizon + 1
            if brake_after is None and target is None:
                action = edge_choice(
                    snapshot, survivors, moves, boxes, self._previous, self._elapsed,
                    self.horizon, margin, drift,
                )
            else:
                action = max(survivors, key=lambda move: move[1:3])[3]
            acceptable = survivors
        else:
            frames, _, _, action = max(ranked, key=lambda move: move[:3])
            if frames > 1:
                turns = turn_survivors(snapshot, boxes, beams, moves, ranked, self.horizon, margin)
                if turns:
                    # Replan next frame. Prefer a witnessed route whose first
                    # input also tolerates a late update before the turn.
                    best = max((move for move in ranked if move[3] in turns), key=lambda move: move[:3])
                    return self.horizon + 1, best[3], turns, None, True
            acceptable = [move for move in ranked if move[0] == frames]
        return frames, action, tuple(candidate[3] for candidate in acceptable), brake_after, False

    def commit(self, action: Action | int, *, frames: int = 1) -> None:
        """Advance decision state using the action that was actually executed."""
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise TypeError("frames must be an integer")
        if frames < 0:
            raise ValueError("frames must not be negative")
        native = Action(action)
        self._observer.commit(native)
        self._previous, self._pending = self._pending, ()
        self._bodies, self._pending_bodies = self._pending_bodies, ()
        self._elapsed = frames
        self._decisions += 1
        if self._bomb_delivery is not None:
            self._bomb_delivery.commit(native, frames=frames)
            self._cooldown = self._bomb_delivery.cooldown
        elif native & Action.BOMB:
            elapsed_after_bomb = max(0, frames - 1)
            self._cooldown = max(
                0, self.bomb_cooldown_frames - elapsed_after_bomb
            )
        else:
            self._cooldown = max(0, self._cooldown - frames)

    def elapse(self, *, frames: int) -> None:
        """Advance cooldown time without counting another policy decision."""
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise TypeError("frames must be an integer")
        if frames < 0:
            raise ValueError("frames must not be negative")
        if frames:
            # No committed input covers the additional interval.
            self._observer = MotionObserver()
        self._elapsed += frames
        if self._bomb_delivery is not None:
            self._bomb_delivery.elapse(frames)
            self._cooldown = self._bomb_delivery.cooldown
        else:
            self._cooldown = max(0, self._cooldown - frames)

    def _forget_an_old_cooldown(self, snapshot: Observation) -> None:
        """Drops the bomb cooldown when a new run has begun.

        The policy object outlives an episode - an entry point builds one and
        runs several with it - so a cooldown spent in the last seconds of one run
        would otherwise carry into the next, which hands out a fresh set of
        bombs. A life count that has gone up is the sign: the run restarted.
        A stage boundary within one run looks the same as anywhere else, so a
        cooldown can survive into the next stage; that costs at most the length
        of the cooldown and needs no state the snapshot does not carry.
        """
        if snapshot.inventory.lives > self._lives:
            self._cooldown = 0
            self._previous = ()
            self._bodies = ()
            self._elapsed = 0
        self._lives = snapshot.inventory.lives

    def _value(
        self, x: float, y: float, snapshot: Observation, boxes: Sequence[dodging.Box],
        lanes: Sequence[dodging.AimLane], *, elapsed: int = 0,
    ) -> float:
        """Score a position and hazards at the same elapsed frame.

        By default `boxes` already describes the position's time (including
        direct current-position calls). With `elapsed`, boxes must instead be
        at the walk origin; advance them exactly once. Search callers cache
        these projections, including hit-frame endpoints of failed walks.
        The hazard set is unchanged: no bullet is scored that was not walked.
        """
        boxes = _endpoint_boxes(boxes, elapsed)
        # Below two bombs, recovering a nearby drop can matter more than aim.
        reserves = snapshot.inventory.bomb_reserves
        urgency = max(0, 2 - reserves) / 2
        return (
            self.position_weight * dodging.position_value(x, y)
            + self.aim_weight * dodging.aim_value(x, y, lanes)
            + self.resource_weight * dodging.resource_value(x, y, snapshot.pickups, urgency=urgency)
            + self.threat_weight * dodging.threat_value(x, y, snapshot.enemies)
            + self.incoming_weight * dodging.attack_value(x, y, boxes)
        )


POLICIES: dict[str, Callable[[], Policy]] = {
    "evasive": EvasivePolicy,
    "fixed": FixedPolicy,
    "random": RandomPolicy,
}
"""The policies the command line entry points can build by name."""
