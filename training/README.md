# The scripted agent

This directory holds the agent layer: a rule-based player that drives the game
from memory reads alone. It exists for two jobs, and both shape the design.

The first job is to prove the loop. Read an observation, choose an action, inject
it, and notice when the run is over: a scripted player is the cheapest thing that
exercises all of that end to end.

The second job is to be a teacher. A deterministic policy that plays a real stage
produces `(observation, action, reward)` rows without a model in the loop, so it
can generate the first dataset and later act as the baseline a model has to beat.

The learned layer starts with online DAgger: the model visits states, the evasive
policy labels them, and supervised updates teach the two action heads. Training
then switches to PPO: pure learner rollouts optimize the shaped game reward and
train the value head after imitation has produced a policy capable of surviving
long enough to collect useful experience. Nothing below depends on that training
choice: scripted baselines and learned policies use the same observation, action
and episode boundaries.

## Layers

```
Policy            decide an action from an observation
  |
Agent loop        per frame: observe, act, reward, record; per run: ending
  |
Episode lifecycle when does a run end, and what happens then
  |
Th10Env           actions and memory-backed transitions (python/auto_th10/env.py)
  |
Session           process handle, memory reads, input injection
```

The scripted loop accepts `GameEnv[F, T]` for backend frames `F` and transitions `T`.
Only `frame.to_observation()` reaches the policy. A transition keeps both original
frames, the applied action, elapsed game frames and the terminal flag. The runner
uses the frame's score for its default reward; recording hooks can still access
backend-specific fields. For TH10 the frame carries the complete memory snapshot;
the PPO feature encoder turns its variable-length entity lists into the fixed tuple
consumed by a model. TH11 frames expose native records as `frame.raw` (including
item IDs, enemy flags, contact timers and timed laser phases). The adapter in
`python/auto_th11/projection.py` converts those records to the policy view without
changing the raw units. Recording and learned policies still require TH10.

Two facts about the layer underneath are worth knowing here rather than reading
again in the sources:

- The game addresses, the offsets inside the structures they point at, and the
  traps that come with them (a neighbour word that looks like the screen family,
  a high score that follows the current one) are documented in `src/th10/internal.h`
  and in the public header.
- A plain game over and the ranking's name entry look alike on screen, so the
  episode lifecycle asks the game which screen it is driving instead of guessing:
  `Session.screen()` names it and hands back that screen's cursor. That cursor is also
  writable (`Session.set_screen_cursor()`), which is what turns leaving the name entry
  from eighteen key presses into one step and a confirm.
- The high score is what the game tracks in a flag of its own, and reading that flag
  as "a name is due" is exactly what walked a restart into the name entry: the
  ranking takes runs the high score does not, so the flag was clear while the game
  waited for a name. The flag is no longer read at all.
- Failures and answers are told apart at the binding rather than here: a snapshot
  read that fails because no stage is loaded raises `GameplayNotActive`, a closed
  session raises `SessionClosedError`, and a tag the binding does not know raises
  `SystemError`. Only the first means "the game is between runs", which is why the
  episode lifecycle catches that one by name instead of catching every
  `RuntimeError` and reading a closed session as a loading screen.

## Restart sequences

Keystrokes are needed to get from one run to the next, and they have to be driven
by observation rather than by sleeping a fixed time: the game's own transitions
are the only reliable clock. They live in `python/auto_th10/restart.py`, next to
the binding, because the episode lifecycle is what calls them.

| Transition | Keys | Status |
| --- | --- | --- |
| Game over, no record, into a new run | open the ending's menu, write the cursor onto 継続する, `<Z>` | implemented in `restart.leave_game_over()`; the entry is read before it is confirmed |
| Name entry, out of it | write the cursor onto 終, `<Z>` | implemented in `restart.leave_name_entry()`; `OnNameEntry.LEAVE` does it, `STOP` refuses |
| Title into a stage | `<Z>` through the menus | not implemented on purpose: entering a stage stays with the player |
| Cold start into a stage | launch, wait out the ~15 s logo, then the above | `th10ctl launch` starts the game; the stage is entered by hand |

Entering a stage is a deliberate hole rather than an unfinished one: a script that
walks menus has to know how many presses each screen takes and what they select,
and a wrong guess lands in a shot type or a difficulty nobody chose. The
environment therefore refuses to run anywhere but in a playing stage, raising
`NotInStage` for the menu, an unknown screen, and a pause menu whose cursor has
moved off `Return to Game`.

The one pause it leaves of its own accord is a game that was already sitting in
one: an update that failed while the stage was paused, or the operator's own
ESCAPE. No run can start behind that menu, so `reset()` taps `Return to Game` -
the entry its cursor opens on - after the checks `resume()` makes, and refuses
anything else on that screen rather than pressing through it.

`Th10Env.pause()` is the controlled exception used at an in-memory trainer's
rollout boundary. The environment enables the background-input bridge when it
opens its session, so it releases the policy's held action and taps `ESCAPE`
without taking focus, then returns only after the stage clock has stayed frozen
for a full sample interval and the pause cursor has been read on `Return to Game`.
Its matching `resume()` rechecks the stage family, snapshot, unchanged frozen
clock, menu and cursor before tapping `SHOOT`, then waits for the clock and
snapshot to become live. Both return the observation at their verified side of
the boundary; `MemoryGymEnv` encodes and exposes those values so the trainer never
reaches through it to the session. If confirmation fails after an input, the
environment is interrupted rather than guessing where that input landed. Calling
`reset()` while paused refuses without discarding this boundary, so the caller can
still resume it safely.

A death can land in the short interval between the rollout's final live snapshot
and the pause menu opening. That boundary is terminal rather than a training
failure: the environment observes `game_over` while waiting for the page, closes
a pause only if its safe `Return to Game` entry is actually present, accounts for
the terminal reward and lets DAgger update and restart normally. If death made
ESCAPE a no-op, it sends no further key on the ending. The run-over page can
appear before the lives field reaches its terminal value, so that verified page
switches the wait from the short pause deadline to the longer stage-transition
deadline without itself being treated as a terminal snapshot. An unreadable
snapshot or an unexpected page is still refused; only an observed `game_over`
takes this path.

A death can also become visible only after the pause has opened: either while the
trainer is updating or in the first frame after `resume()` closes the menu. That
is the same terminal boundary, not a resume failure. The pause is still closed
only from its verified `Return to Game` entry; the terminal snapshot, reward and
frame count are then returned through `MemoryGymEnv` and attached to the DAgger
rollout so the next iteration can restart normally.

The game over menu is walked for the same reason. Its cursor opens on
`Quit and Return to Select`, so a driver that only keeps pressing `<Z>` retreats to
the title and then has to walk RANK, PLAYER SELECT and WEAPON SELECT to get back
into a run - the three screens this layer has no business choosing on. The
sequence moves onto `継続する` instead, which starts the next run on the spot with
the difficulty and the character already chosen, and it finds that entry by
reading the cursor rather than by counting presses from where it expects the
cursor to be. A game that does end up at the title is refused rather than pressed
on from: the entry one press away from that path is the replay-save list, whose
name entry has no scripted way out (`docs/game-ui.md`).

The name entry behind the same ending is the case that was left open for a long
time, and what closed it was reading the cursor instead of counting presses: the
screen is a grid the game lays out 13 cells per row, `終` is its last cell, and its
cursor can be written directly. `restart.leave_name_entry()` writes and verifies
that cell before it confirms, which records the name the game already holds - nothing
types into the grid - and puts the ending's menu back with its cursor on
`継続する`, ready for the sequence above. What the grid is *not* used for is
choosing a name: `OnNameEntry.LEAVE` answers the ranking, and a caller that wants
its own name has to say so in the game by hand.

A game over is the exception, and only when it was already on screen before the
first episode: that ending was left there by an earlier attempt, and clearing it is
a fixed sequence of presses rather than a choice, so `reset()` does it under any
settings. An ending the environment produced itself is a different matter -
`OnDeath.STOP` leaves it alone. That is why one episode keeps its ending on screen
while several restart between them, which is what `Settings.for_episodes()` decides.

A run continues across its stage-loading screens. The game's frame counter can
change before the next stage object is ready, so `step()` releases the current
keys and waits up to `transition_timeout_s` for a readable snapshot instead of
ending the episode. A real menu is still refused immediately.

The name entry row used to be the unknown this layer stopped on, and the flag
detour described above was an attempt to answer it from the wrong signal. It is
measured now (`docs/game-ui.md`): the grid is 13 cells per row, `終` is its last
cell, and the cursor is readable, which is all a sequence needs to walk it. What is
still not modelled is the name itself - nothing types into the grid.

## Policy observations

The episode loop keeps the original TH10 frame for recordings and RL. Before a
scripted decision, `Snapshot.to_observation()` projects it to `auto_th.Observation`.
The policy sees logical coordinates, movement limits and speeds per game frame,
pickup effects and bomb reserves, not an executable name, raw item IDs or the
cost of a bomb. Hazard tuples are shared. Unknown readiness permits an affordable
bomb request subject to the policy cooldown; an explicit refusal blocks it.

## The evasive policy

`EvasivePolicy` is the scripted player. Every frame it enumerates the key
combinations the game accepts - eight directions plus standing still, each at
focus speed and at full speed - walks each candidate a dozen frames into the
future past the bullets, lasers and enemies in the snapshot, and drops the ones
that are hit. The survivors are ranked by a value function: low on the field and
centred is safe, lined up under an enemy is where the shots land, near a resource
point is worth the risk, and standing in the path of a bullet that is on its way
costs. Only the nearest power drop gets an extra pull below two bombs of power,
doubled below one bomb. The bonus falls to zero 144 pixels from the candidate
endpoint, even if a non-power item is closer. Dataset schema 2 records the raw
pickup ID as `kind`; RL feature schema 4 still encodes positions only.

Aim requires the shot box to extend ahead of the player both now and at the
candidate endpoint. Each pixel of width above 22 offsets three pixels of
lateral travel, capped at one full-speed walk or 60 pixels, whichever is less.
This is a preference for wider targets, not an estimate of their health. The nearest collidable body adds a penalty that fades
quadratically to zero at the edge of the proximity range. Neither preference
can override the survival check.

The player model compares observed displacement with the **committed** input,
not the teacher's recommendation. Consistent residuals on an unclipped axis
estimate local drift. Two matches are needed; the estimate smooths new evidence
and drops on reversal or disappearance. Only single-frame transitions qualify:
elapsed frames can include time before the input took effect. Life changes,
observed invulnerability, rescue windows and missing input break the history. Drift
changes walk endpoints, including after braking, and hazard reach and ranking;
it never rewrites the selected keys. This is a local approximation, not a
model of the source of a force or of reversed controls.

Contact geometry is independent of the shot target: a small target can carry
an expanding circle. The policy estimates body motion from mutually unambiguous
matches over one to four game frames. It extrapolates positive radius changes
for up to eight frames and never assumes further shrinkage. These are heuristics:
new bodies, ambiguous crossings and sudden changes without a visible precursor
use current geometry until motion can be measured. The default body scan includes
size and projected travel; an explicit scan radius still limits centres.

Against a single central enemy, a full circle of bullets translating together
(no lasers) switches the endpoint preference to a moving tangent around the
shooter. The aim is to draw successive volleys away from the next opening.
It uses only current positions and velocities, not a spell ID, recorded path
or timer. The walk still rejects collisions and checks every reachable arc
rather than just the nearest bullets inside the usual scan radius. To leave room
for the next dodge, it penalizes endpoints near projected hazards 6, 12 and
18 frames beyond the walk. These estimates cannot trigger a bomb. When the pattern
disappears the usual aim and pickup preferences return.

In the ordinary hazard scan, endpoints inside a 60 px boundary strip lose
position score quadratically on each axis, without ruling out a necessary
wall dodge. If the best straight walk ends within 30 px of a boundary, the
policy probes up to three top choices for a way out: wait or head in a
cardinal direction for up to 12 more frames. This reuses at most 24 nearby
hazards and only breaks preferences between short-term survivors. It cannot
predict new spawns, and finding no exit does not by itself trigger a bomb.

If no straight move survives, the policy tries braking after four,
three, two or one frame to fit into narrow gaps. If braking also fails, a
bounded search tries changing direction, starting just before impact and
backtracking to earlier turns. Only routes that survive the full horizon
qualify (trace: `turned`); only the first input is committed. Without such a
route the policy chooses the move that lasts longest. Below
the power cost of a bomb, with no lasers or enemies in the hazard scan,
it also tries a tighter two-pixel safety margin and
switches only if that extends the predicted walk. This is a last-resort
heuristic, not a measurement of the player's hitbox. The policy alternates the shoot key to advance dialogue only when there
are no lasers, no bullet within 33 pixels of the player, and either no enemies
or a single enemy with no bullets on screen. Fresh Z presses advance dialogue
while holding Z does not.

The arithmetic is in `training/dodging.py` as pure functions over a Snapshot, so
it can be tested without a game and tuned in one place. The constants and the
shape of the value function come from TH10AI
(`D:\projects\TH10AI\Src\GameManager.cpp`), a rule-based player for this same
game that reads the same memory through the same offsets. Three differences are
deliberate: the value is read once per move, at the position it ends on, rather
than at every state a BFS passes through, which is what keeps the search cheap
enough for Python; the walk looks twelve frames ahead where the reference searches
four, which is still short enough that a move is not extrapolated far past what
one key press can actually promise; and the bomb cooldown is a frame counter,
because the snapshot carries no invulnerability flag to read.

Two of these are worth knowing before tuning, because both were measured and both
went the way that is not obvious. `horizon` wants to be *short*: lengthening it
to a second of play made the policy worse, not better - it starts steering around
bullets that are still far away, extrapolating a single held key for a second of
flight, and in a stage whose bullets mostly fall it ends up living at the bottom
edge. And the term that actually stops the policy standing still is
`attack_value`, the penalty for a spot a bullet is flying towards: without it the
value function parks the player in the middle of the bottom half and waits, which
looks exactly like a policy that has stopped working. `INCOMING_RADIUS` is
deliberately narrow for the same reason: a band wide enough to see the whole stage
starts moving the player around the whole stage.

Live Easy snapshots support one velocity step per frame for most bullets.
Each game supplies speeds and bounds through `Observation.movement`. Pass that
value explicitly to `moves`, `survival` and `ring_forecast`. For TH10, movement
clamps to the measured Reimu A limits (x ±184, y 32–432), not the reference
scoring map. The scripted policy tests oriented laser segments instead
of their axis-aligned envelopes. It estimates axial speed from successive
observations with unique, unchanged angles and matching sizes, accounting for
elapsed frames. Two Extra volleys moved about six pixels per frame. Unmatched
beams stay static; the width and endpoints remain reference assumptions.

### Measuring decision latency

Run `pixi run bench-policy` without a game. It compares radial bursts and
translating rings at the same 1,200 synthetic bullet positions, checks which
path is selected, then reports median and p95 latency over 200 warmed-up
`recommend()` calls per scene. Compare runs on the same machine under similar
load. This excludes snapshot acquisition, input, and waiting for the stage
clock; it measures neither end-to-end frame time nor survival.

## Running the agent

All four entry points require `--game`. Scripted play accepts `th10`, `th11`, or `th15`;
collection, training and model evaluation currently accept only `th10`.

For TH10, start a [verified executable](../README.md#manual-testing) and enter
a stage by hand. These commands use the background-input bridge:

```powershell
pixi run play --game th10 --episodes 3 --policy evasive
pixi run python -m training.collect --game th10 --out runs/first.jsonl
pixi run python -m training.train --game th10
pixi run python -m training.evaluate_model --game th10 --checkpoint runs/policy/latest.pt
```

For experimental TH11 scripted play use the original windowed 1.00a
`th11.exe` (not a localized executable), with keyboard polling, not DirectInput.
Enter a stage manually, pause with **Return to Game** selected and leave the
window unminimized. Run one command at a time:

```powershell
pixi run build
pixi run ctl11 snapshot
pixi run ctl11 hold 10 left focus shoot
pixi run play --game th11 --policy evasive --max-steps 30
```

TH10 scripted evasive play confirms bomb requests from subsequent power evidence.
A request no longer immediately starts the 240-frame estimate. Unconfirmed requests
use at most three pulses, each spanning two observed game frames, separated by two
released frames. The delivery window is capped at 12 game frames **or** 12 decisions;
a continuously dangerous scene cannot immediately rearm an exhausted request.
These pulse limits are controller heuristics, not measured input or deathbomb timing.
Movement search, collision margins and predictive bomb thresholds are unchanged.
This mode is currently enabled by `play --game th10 --policy evasive`, not by
collection, model evaluation or training.

A same-life net power drop of exactly 1.00 within the window is consumption evidence,
not proof of the game's input sampling or invulnerability. It may appear one snapshot
late. Any other power change is ambiguous: retries stop and a conservative 240-frame
lockout prevents repeated spending, without recording confirmation. A life change or
terminal transition cancels the pending request before evaluating power. Pickups can
completely mask spending, so power-only confirmation cannot guarantee one bomb per
request; reliable game-side bomb/gate state remains a live-verification task.
TH10 still does not expose a measured deathbomb window.

TH11 scripted evasive play waits for a confirmed deathbomb window before
spending power. Conservative laser predictions can otherwise exhaust reserves
without an actual hit. This trades advance protection for economy: a stall
that skips the entire rescue window can still cost a life. TH10 does not
expose this window and keeps predictive bombing.

For experimental TH15 scripted play, use the verified windowed 1.00b executable
in Pointdevice mode on Easy, Normal, Hard or Lunatic. Difficulty is read from the
game; no command-line difficulty option is needed. Legacy and Extra remain unsupported.
Enter a stage manually and pause with **Return to Game**
selected. Leave the window unminimized; it need not have focus. Run only one
controller, on its starting thread, and do not force-kill it. The evaluator uses
the [TH15 background backend](../README.md#manual-testing) and the unchanged
shared evasive policy:

```powershell
pixi run python -m training.evaluate --game th15 --policy evasive --max-steps 900 --trace runs/play15.jsonl
```

The shared evasive policy can request a predictive bomb or rescue a confirmed
hit. TH15 1.00b accepts rescue on player state 4 ticks 0 through 7, subject to
stock and the game's bomb gate. This is separate from collision immunity. The
trace records requests and input, not proof of success: check the stock drop
and return to normal play. Fragments and full bombs both count as reserve
pickups; only completed bombs are spendable.

This runs one attempt across stages. The evaluator releases keys during loading
and continues from the next stage's observation without pausing or reporting
`clear`. A chapter failure ends the attempt as `game_over` without confirming
retry. Final-game clear detection is not yet supported for TH15. Use a
step limit for bounded runs. On exit, the backend releases keys and attempts
to pause if gameplay is still running in the expected stage. Movement constants
are calibrated to the tested shot type, not automatically selected by character.
The adapter keeps contact-only bodies as hazards; the shared policy can also
consider those bodies when aiming.

For any supported game, add `--trace PATH` to scripted play to create a **new** local
JSONL file (existing files are never overwritten). Tracing is off by default.
Inspect event windows offline without opening a game:

~~~powershell
pixi run play --game th11 --trace runs/play11.jsonl
pixi run python -m training.trace runs/play11.jsonl --event life_lost --context 15
~~~

The version-2 run header identifies the game, policy, prediction horizon and optional
snapshot context. Each step
records the before/after player state, object counts, requested and applied keys,
and events. `bomb` distinguishes pending, confirmed, ambiguous and exhausted delivery,
with attempt count, elapsed game frames and estimated cooldown. `bomb_pending`,
`bomb_retry`, `bomb_confirmed`, `bomb_unconfirmed`, `bomb_ambiguous` and `bomb_cancelled`
are delivery events; `bomb_applied` still means submitted input, **not** game acceptance.
Decision and environment-transition durations are wall-clock seconds, not input
sampling acknowledgements or measured key-hold durations. They exclude trace writing.
Frame offsets start at zero per episode; `frames` is elapsed game time,
not necessarily input duration. Each completed episode has an end row. A trace
is diagnostic, not a full snapshot recording or an input replay by default.

For a bounded geometry window around bomb requests/outcomes, deaths and termination,
opt in to complete **projected** observations (not raw native memory):

```powershell
pixi run play --game th10 --policy evasive --trace runs/play10.jsonl --trace-snapshots 12
```

This adds `type: "snapshot"` rows for up to 12 decisions before and after each event.
Overlapping windows are merged without duplicate snapshots and never cross episodes;
context is limited to 0–120 decisions, with zero retaining only event snapshots.
The in-memory lookback is bounded, but repeated events can make the output large.
Serializing and writing geometry can increase control latency: leave this option off
for baseline latency/survival comparisons. Ordinary `--trace` retains compact records
and does not buffer geometry. The event-window CLI reads compact step rows from both
trace versions and ignores interleaved snapshot rows.

Omit `--event` to see all events. Context counts decisions, not frames. Look for
`action_changed`, `frame_gap`, `no_progress`, `life_lost`, `life_gained`, `power_drop`,
`deathbomb_window`, `bomb_requested`, `bomb_applied`, `drift_start`, `drift_stop` and
`terminated`. Applied means reported by the environment, not proof a bomb fired.
Evasive decisions include estimated drift, cooldown, bomb reason, ring target,
margin, box and alternative counts, and planned braking time. A null first hit
means no predicted collision within the horizon or a rescue that skipped search.

The snapshot command is read-only. Both control commands share a thread-local
keyboard queue with TH11, without switching focus, sending desktop keystrokes
or writing game memory. TH11 can be foreground for viewing. Unlike the TH10
bridge this does not isolate physical input: avoid pressing gameplay keys or
using a controller while watching. Switching away may still pause the game;
the backend requests polling again but never auto-resumes an unexpected menu.
If a window drag freezes the stage clock during a step, the backend keeps the
same action pending and polls less often after one second. Only actual game
frames count toward policy timers. After 30 seconds without progress it releases
input, attempts to pause and reports a timeout.
On a stage clear the backend releases input and waits past frame 30 of the
new stage, since deferred setup can reset the clock a second time. Only the
final stage clock contributes to the transition's frame count.
A limited run requests pause on exit; if control is lost, check the game before
retrying. There is no foreground fallback. One episode only; no menu restart.
Live smoke testing so far covers Easy stage 1, not higher difficulties or all
enemy/item states and endings. Enabling other difficulties does not validate their
patterns; use a bounded smoke run first.
TH11 projects the moving and timed straight lasers observed in stage 3 at their
current length. Timed widths above 32 are adjusted to preserve their larger
collision half-width in the shared policy. Growing tips are included conservatively.
Timed warnings remain visible but are not treated as active hazards; fading beams are dropped.
This approximates the danger area rather than reproducing the exact collision box.
Unverified laser types stop the run.
TH11 reports circular bullets by diameter and keeps enemy shot targets separate
from contact circles. Custom contact handlers still use the target rectangle as
an approximation; their actual geometry is unknown.
Bomb requests require a whole power level and an open input gate. A confirmed
post-hit rescue window takes priority over the policy's estimated cooldown.

Use a short smoke run before a longer training session, with an unused checkpoint directory:

```powershell
pixi run python -m training.train --game th10 --dagger-iterations 2 --ppo-iterations 2 --horizon 256 --updates 4 --batch-size 128 --ppo-epochs 2 --ppo-batch-size 128 --checkpoint-dir runs/smoke
pixi run python -m training.evaluate_model --game th10 --checkpoint runs/smoke/latest.pt --max-steps 2000
```

Training writes a separate timestamped TensorBoard run below
`runs/tensorboard/`. Start the monitoring page in another terminal and open
`http://localhost:6006/`:

```powershell
pixi run tensorboard --logdir runs/tensorboard
```

The dashboard separates imitation losses, DAgger state, PPO losses, rollout
behavior and completed-episode results. Use `--tensorboard-dir PATH` to put the
timestamped run under a different root, then pass that same root to
`pixi run tensorboard --logdir PATH`. The console summary remains available for
quick checks.

`--dagger-iterations` defaults to 100. After those finite supervised iterations,
`--ppo-iterations` defaults to `inf`: reinforcement learning then ends only when
the game refuses to play (`NotInStage`) or at Ctrl+C. Pass
`--ppo-iterations 0` for a DAgger-only run. Each completed iteration publishes
`runs/policy/latest.pt` after verifying the resume boundary. An interrupt names
both the phase and iteration where it stopped.

`NotInStage` and other operational failures keep their traceback so the exact
pause, resume, reset or restart call remains visible. Held input is released on
every exit. An exception during an update leaves the game paused; after handling
the failure, resume manually with `Z` or restart training, whose `reset()` leaves
that menu only from `Return to Game`.

- `training/policy.py` - `FixedPolicy`, `EvasivePolicy` and `RandomPolicy`,
  behind one `Policy` boundary.
- `training/dodging.py` - the geometry `EvasivePolicy` decides with: hazard
  boxes, the frame a move is first hit on, and the value of a spot.
- `training/loop.py` - `run_episode()` / `run_episodes()`, which hand complete
  state-action-state transitions and every episode to callbacks.
- `training/dataset.py` - the versioned JSON representation of a transition,
  including every field in both memory-backed observations.
- `training/collect.py` - writes those transitions as JSONL rows under `runs/`.
- `training/rl/features.py` - feature schema version 4: a bounded fixed-length
  tuple made from the memory snapshot, bomb history, and the previous movement
  plus its hold age. It keeps larger configurable entity sets, ranks bullets by
  future closest approach, adds explicit bomb availability and bullet-threat
  features, and pads every entity type with validity masks. The teacher receives
  this same bounded view instead of consulting information hidden from the model.
- `training/rl/actions.py` - action schema version 1: 17 valid movement choices
  and a binary bomb choice. Shooting stays outside the learned action for now so
  combat can hold it and dialogue can pulse it without teaching the model that
  game-specific convention.
- `training/rl/teacher.py` - the reusable DAgger annotation boundary. Its
  `EvasiveTeacher` projects `EvasivePolicy` decisions onto the model's movement
  and bomb heads. Its preferred movement is the hard imitation label, while the
  other horizon-safe movements form a weaker safe-set constraint. It advances
  cooldown state from the learner action reported through
  `feedback()` rather than from advice the learner may have ignored.
- `training/rl/model.py` - type-specific shared entity encoders followed by
  learned-query multi-head attention pooling. Global and pooled entity context
  feeds the actor; the critic sees a detached copy, so value errors cannot erase
  the shared DAgger representation. Movement and bomb share the actor only.
- `training/rl/checkpoint.py` - atomic checkpoint writes and strict loading. A
  loader reconstructs all three specs from versioned metadata, verifies that the
  feature size and weight shapes agree, and returns the optimizer state without
  executing arbitrary checkpoint code. Current checkpoints also carry the
  DAgger aggregate, phase counters, beta, hyperparameters and Python/DAgger/Torch
  random states needed by `training.train --game th10 --resume`.
- `training/rl/imitation.py` - hard cross-entropy for the teacher's preferred
  movement, a weaker safe-set probability loss, and weighted bomb cross-entropy. DAgger uses natural
  sampling by default with only a modest positive bomb weight, and reports
  preferred-action, safe-action and bomb accuracy separately.
- `training/rl/dagger.py` - bounded aggregation, beta-mixture rollouts and the
  fixed-horizon pause/update/resume transaction. A failed update deliberately
  leaves the game paused; a collection failure stops the environment and releases
  held input.
- `training/rl/ppo.py` - pure learner rollout collection, frame-discounted GAE,
  advantage normalization and shuffled PPO epochs. Movement and bomb have
  separate clipped ratios and entropy weights, and every PPO minibatch retains
  a small DAgger anchor to limit policy forgetting.
- `training/rl/rewards.py` - survival progress, deliberately small clipped score
  progress, and explicit penalties for a lost life and game over. A valid bomb
  is free; requesting one without enough power or during cooldown is heavily
  penalized. The policy masks that unavailable action during its own rollouts.
  visible in the step metadata so a run shows what the policy is optimizing.
- `training/rl/gym_env.py` - the Gymnasium adapter. Its observation is the
  bounded feature vector, its `MultiDiscrete([17, 2])` action is movement plus
  bomb, and it releases held input whenever an episode terminates or is
  truncated. It is the only module that imports Gymnasium and NumPy, but
  `training.rl` re-exports it, so importing anything from that package - the
  action, feature and reward protocols included - needs them.
- `training/shooting.py` - the fixed combat/dialogue shooting rule shared by the
  scripted baseline and the Gymnasium adapter.
- `training/train.py` - the two-phase DAgger/PPO entry point. It first decays the
  probability of executing teacher actions, then removes the teacher from the
  action path and optimizes on-policy reward. It atomically writes model,
  optimizer and schema metadata to `runs/policy/latest.pt` after every
  iteration, and
  writes losses, rollout behavior, completed-episode results and run
  hyperparameters for TensorBoard. Both phases serialize a hidden staging
  checkpoint while the game is paused and promote it with one atomic rename
  only after the resume boundary has been verified; a late PPO terminal replaces
  the staged file with its corrected update before that promotion.
- `training/evaluate_model.py` - deterministic checkpoint evaluation. The model
  alone controls movement and bomb; the evasive teacher only labels those same
  states so the report can include movement agreement and bomb precision/recall
  beside score, survival frames and bomb count.

`evaluate_model --game th10 --max-steps` is a bounded single-episode diagnostic. It cannot be
combined with multiple episodes: reaching that artificial limit releases input
but does not end the physical run, so resetting model and teacher history there
would mislabel a continuation as a fresh game.

The adapter is constructed directly after installing the training extras:

```python
from training.rl.gym_env import MemoryGymEnv

env = MemoryGymEnv(action_repeat=1, max_steps=60_000)
observation, info = env.reset()

env.close()  # releases the game session the adapter built
```

`pixi run test-training` runs the RL subset of the Python tests, including
protocol, reward, model, DAgger, PPO, and adapter suites. `pixi run test-python`
also includes these tests. The Pixi environment locks Gymnasium, NumPy and CPU PyTorch.

`action_repeat` defaults to one because bullet avoidance needs frame-level
control. `max_steps` counts model decisions rather than raw game frames; the
`frames` and `delta_frames` info fields retain the actual stage-clock progress.
The reward constants are starting scales, not tuned claims. Evaluation should
continue reporting raw score and survived frames independently of shaped reward.
DAgger and PPO do not accept `max_steps`: their own fixed `horizon` is the
resumable rollout boundary, while a Gym truncation releases input but cannot
freeze the still-running game for an update. PPO raises on an unexpected Gym
truncation instead of treating it as a terminal state. It bootstraps a live
rollout from the value at the verified pause boundary, never bootstraps a true
game over, and raises the per-frame discount to each transition's measured
`delta_frames`. A live resume happens after that rollout has already been
optimized and has no policy action to credit; its reward and frames remain in
episode and rollout metrics but are not folded backward into the preceding PPO
advantage. A terminal resume is different: it corrects that rollout's return,
rolls back the provisional update and trains it again without bootstrapping.

The teacher is queried alongside the learner rather than substituted for it:

```python
import numpy as np

features, _ = env.reset()
teacher_annotation = teacher.annotate(env.raw_observation)
teacher_label = teacher_annotation.action
learner_action = model.act(features)  # returns ModelAction
features, reward, terminated, truncated, info = env.step(
    np.asarray([learner_action.movement, learner_action.bomb], dtype=np.int64)
)
teacher.feedback(learner_action, frames=int(info["delta_frames"]))
```

`feedback()` comes only after the action was successfully applied. This keeps the
teacher's bomb cooldown on the learner's real history and the game's actual frame
clock: ignoring a recommended bomb leaves it available as the next label, while
a learner-selected bomb starts the cooldown even when the teacher preferred not
to spend one. `reset()` clears the annotation pairing and state for a genuinely
independent trajectory; a PPO rollout boundary in the middle of the same game
must not call it.

Only the current checkpoint format is accepted; older formats are rejected for
both evaluation and resume. The format version and schema validation are defined
in [rl/checkpoint.py](./rl/checkpoint.py).

Resume an interrupted run from its latest checkpoint with:

```powershell
pixi run python -m training.train --game th10 --resume --checkpoint-dir runs/policy
```

The checkpoint directory also receives an immutable snapshot every 25 global
iterations, at the DAgger-to-PPO boundary, and at the end of a finite run. To
branch from one without colliding with the original run's immutable files, give
`--resume` that checkpoint's path and select a fresh destination directory:

```powershell
pixi run python -m training.train --game th10 --resume runs/policy/iteration-00000125-dagger-00000100-ppo-00000025.pt --checkpoint-dir runs/policy-retry
```

The saved training hyperparameters are restored, while
`--dagger-iterations`/`--ppo-iterations` remain total phase limits. Resuming requires
complete training state, including the aggregate buffer and RNG state. The live
game is external state and is not checkpointed: resume attaches to its current
stage position and starts a new rollout boundary there.

Open: tuning DAgger and PPO against a real stage. A name of its own for a record worth keeping also remains outside the
scripted lifecycle.
