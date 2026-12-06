# Model evolution: 2026-12-06

This log distinguishes archived observations, supervised fit, episode holdout
validation, online updates, and complete real-game evaluation. None substitutes
for the others. Paths under `data/` and `runs/` below are local artifacts excluded
from Git; checkpoints, logs, recordings, and game assets are not committed.

## Bounded-teacher recording and reserved episode

Collection behavior is defined by `42dafea` and low-overhead compression by
`d72502c`. The successful second collection attempt used
`bounded-observation-actual-feedback-episode-reset-v1`: the same bounded
`EvasiveTeacher` observation as online training, feedback from executed actions
and actual elapsed game frames, and reset at episode boundaries. Schema 2 still
stores complete snapshots on both sides; bounded decisions do not imply that the
archived entity arrays are truncated.

The completed dataset is
`data/trajectories/teacher-bounded-v2-20261206`. An independent read-only audit
verified the compressed member hash/size, manifest count, schema, snapshot
continuity, and all ten recorded source-file fingerprints. Evidence is in
`runs/evolution-20261206/bounded-v2-verification.json` and
`bounded-v2-summary.json`. The collection exit marker records exit code 0.

- Manifest SHA-256: `95a0c2b1122ad138f767717be142264d9a289907a269d2ca0f01adf6021ac857`.
- Compressed records SHA-256: `aa04a78db26c44695f9cfb8f7631c5f0d56b843f0cbbbd4743338843380a1ccc`.
- Compressed size: 387,026,977 bytes.
- Producer: `script/evasive`; 36,541 transitions and 38,251 actual game frames.

| Physical episode | Transitions | Game frames | Final score | Executed BOMB action records | Transitions spanning >1 frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 22,873 | 23,339 | 2,566,355 | 15 | 430 |
| 1 | 13,668 | 14,912 | 491,973 | 13 | 873 |

Both episodes start at score 0, power 80, lives 2, and player `(0, 400)`. Each has
exactly one terminal transition, with `game_over` false in every pre-action
snapshot and true only in the final post-action snapshot. Episode 0 ends at power
18 and lives -1; episode 1 ends at power 8 and lives -1. These were Continue
entries. The stage number was not recorded and must not be inferred from the
score, power, survival, or scene identifier. They are not controlled fresh stage-1
runs and cannot establish an improvement over the frozen model.

The observed per-snapshot life decreases/increases are 4/1 and 3/0 respectively,
including the final `0 -> -1` transition. They are sums of observed net changes;
a death and an extend within one observation interval can cancel. BOMB action
bits count executed requests, not independently verified successful in-game
bombs. The 1,303 multi-frame transitions contain no fabricated intermediate
observations. Zero-frame transition count is 0.

The producer's FeatureSpec is schema 4 with enemy/bullet/laser/resource limits
16/64/8/16. Pre-action arrays exceed those limits as follows; the full arrays
remain available for later analysis.

| Array over model limit | Episode 0 count | Episode 1 count |
| --- | ---: | ---: |
| Enemies | 18 | 0 |
| Enemy bullets | 13,419 | 7,372 |
| Enemy lasers | 2,073 | 114 |
| Resources | 7,583 | 3,144 |

The failed first bounded attempt stopped after 3,000 steps because its wrapper
incorrectly read nonexistent `Snapshot.stage_frames`. Its incomplete package was
rolled back. A subsequent disposable continuation ended the interrupted game and
was excluded from training. Only the successful complete v2 package above is
used here; this does not relabel the older unbounded producer's recordings.

The complete v2 episodes were partitioned without changing transition objects or
original episode IDs:

- Training: `data/trajectories/teacher-bounded-v2-episode0-train-20261206`, 22,873
  transitions from episode 0.
- Reserved holdout: `data/trajectories/teacher-bounded-v2-episode1-holdout-20261206`,
  13,668 transitions from episode 1.

`runs/evolution-20261206/bounded-partitions.json` binds these selections to the
parent manifest fingerprint. Its exit marker records exit code 0. Both child
manifests preserve teacher provenance and identify the parent, selected episode,
selection script fingerprint, and role. Selection created new exclusive outputs;
it did not alter the archived parent. The children are derived selections of one
source, not two independent data sources. The holdout is a separate physical
recording episode, not proof of previously unseen geometry, prefixes, or levels.
It is reserved from optimization and may be used for candidate selection; the
final test remains complete fresh-game evaluation.

## Comparison protocol

The frozen iteration-1184 checkpoint is
`runs/evolution-20261206/baseline-iteration1184.pt`, SHA-256
`dc69219ed613f47893b06df7f0cd3294c52a9be806426a199dbdecd7cf46a480`.
The original `runs/ppo/latest.pt` and all earlier checkpoints are preserved.
Earlier three-game baseline results used insufficiently controlled entry
conditions and remain exploratory; they are excluded from the formal comparison.

Each formal case returns to the title and uses GAME START. Captures of the rank,
player, and weapon pages are retained per case; the weapon image is checked for
Easy, Reimu, and the highlighted homing-amulet shot before starting. Setup-menu
defaults are not accepted as verification. Before accepting a run, native reads
must show initial score 0, power 0, lives 2, player `(0, 400)`, and paused stage
clock exactly 120. A low new clock and a fresh snapshot must be seen together
before waiting for that pause; Scene.STAGE alone can appear while loading still
exposes an old clock. A failed loading calibration is excluded and retained as
`controlled-loading-calibration-excluded.json/.bmp`.

Every accepted model case uses deterministic actions, the same FeatureSpec and
teacher, a complete episode without a step limit, and score-scaled evaluation
reward. Raw game score and accumulated observed stage-counter deltas are primary
outcomes. Across a stage-clock reset, the unsampled old-stage tail is unavailable;
a zero new clock contributes a synthetic one frame. These totals are not exact
physical elapsed frames. Runtime multi-frame step histograms, teacher confusion
counts, and observed life-count
changes are retained. Life-count changes are lower bounds on events, not exact
death/extend counts. The first controlled case used the older field names
`life_losses`/`life_gains`; they have this same observed-net-change definition.

Only the primary agent controls the game. Experimental controller processes
share an exclusive lock, release held input on exit, and verify a paused or
terminal state. A cleanup failure produces a failed exit and retains the lock
for inspection. Loading-time cleanup must not mistake an old terminal or pause
screen for a safe post-load state. Eight no-game fake-session checks cover
running, terminal, stalled clock, loading with an old terminal or pause, UNKNOWN
before or after Escape, and failed-cleanup lock retention. UNKNOWN is never
accepted as a verified safe scene. These checks exercise the local experiment
controller, not a new production input backend.

## Offline weight comparison and candidate selection

Both buffer-only runs initialized from the frozen iteration-1184 model and used
20 epochs, batch 512, learning rate `0.0001`, seed 1729, and two Torch threads.
The aggregate contains 92,329 samples and 197 bomb positives. Its internal split
is 71,887/20,442 samples with 155/42 bomb positives. The initializer had already
seen this aggregate, so the suffix metrics are fitting diagnostics, not
independent validation. Final suffix movement accuracy was 64.41%/64.29% for
weights 4/16; bomb true positives were 22/42 and 23/42, with 54/74 predicted
positives. The heavier weight did not establish a generalization improvement.

Both runs imported pretrain source SHA-256
`662248926a2d63f29af042486bbea19bb6c63f736d677c9e8e74b9d8e7bed14a`.
Their later on-disk Git HEAD must not be used to claim they ran the final numeric
protection changes. Each output passed checkpoint loading; the subsequent
bounded-episode runs used pretrain source SHA-256
`074e66b8076b1a1d213a23e2dd933b90ea80f168196a9ab8eabfd3b9e89277a3`,
including the final finite-loss/model checks. The bounded runs initialized from
the corresponding buffer candidate, optimized only episode 0 for three epochs
with the same batch/lr/seed, and retained all 22,873 examples. Their single
training episode has no internal held-out split.

All five models were then evaluated on the reserved physical episode 1: 13,668
samples, 13 teacher bomb positives and 13,655 negatives. No candidate optimized
these samples. The common evaluation bomb weight was 4; raw-head predictions are
reported without the deployment bomb-availability mask.

| Model | Preferred movement accuracy | Bomb TP / teacher positives | Predicted bomb positives | Bomb false-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Frozen baseline | 63.2792% | 1 / 13 | 105 | 0.7616% |
| Buffer weight 4 | 67.5812% | 3 / 13 | 58 | 0.4028% |
| Buffer weight 16 | 67.6105% | 2 / 13 | 82 | 0.5859% |
| Bounded episode 0, weight 4 | 71.9783% | 0 / 13 | 7 | 0.0513% |
| Bounded episode 0, weight 16 | 71.8393% | 2 / 13 | 41 | 0.2856% |

`bounded-heldout-comparison.json` records full metrics, checkpoint hashes and the
holdout fingerprint; `fit-bounded-weights-exit.json` records exit 0. Weight 16 is
selected for the next online experiment: movement accuracy is within 0.14
percentage points of bounded weight 4 while retaining two bomb true positives;
weight 4 misses all thirteen. This is a limited selection rule over one episode,
not evidence that 16 is an optimal weight or that the model plays better.
`offline-selection.json` records the decision. The selected checkpoint is
`runs/evolution-20261206/offline-bounded-w16/pretrained.pt`, SHA-256
`dc797d7971499ba732b474c8e447634e785f7cc7ee336d5ff483bd56a916ba59`.
It is evaluation-only; online work must initialize a new training state rather
than resume a nonexistent optimizer or curriculum.

## Completed controlled frozen baseline

All three cases meet the fresh-title configuration and exact paused-clock-120
checks above and end naturally in game over, without an episode step cap. Their
exit markers are 0. `controlled-baseline-summary.json` verifies their accepted
starts and frozen checkpoint hash before aggregating them.

| Case | Score | Observed counter frames | Steps | Bomb requests | Observed life decreases / increases |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled-baseline-1 | 366,775 | 6,258 | 6,182 | 3 | 3 / 0 |
| controlled-baseline-2 | 664,596 | 10,294 | 10,238 | 4 | 3 / 0 |
| controlled-baseline-3 | 396,965 | 5,990 | 5,957 | 3 | 3 / 0 |
| Mean | 476,112 | 7,514 | | | |

Median score is 396,965; median frames is 6,258. Combined teacher bomb confusion
counts are TP 0, FN 12, FP 10. These compare requests on observed decision states,
not distinct dangerous events or successful bomb activations. The old Continue
baseline and failed loading calibration are excluded.

One complete offline weight-16 pilot used the same protocol before online
training: `controlled-offline-w16-1`, score 929,826, 15,570 frames, 15,530 steps,
game over, six bomb requests, observed life decreases/increases 3/0, and exit 0.
Its teacher bomb confusion is TP 1, FN 46, FP 5; ignored recommendations can recur
on consecutive states, so FN is not a count of independent emergencies. One
pilot is insufficient for the final three-game candidate comparison. Real online
updates and the complete post-training comparison remain necessary.

## Auxiliary frozen-actor bomb-head probe

`runs/evolution-20261206/bomb-head-probe-v1` tests whether the selected offline
actor already contains useful bomb information. The actor, encoders, movement
head, critic, and all non-bomb buffers remain bitwise unchanged. Only separate
copies of the actual `Linear(128, 2)` bomb head are optimized: 258 parameters,
Adam learning rate `0.001`, batch 512, seed 1729, and 20 natural-distribution full
passes. Weights 16 and 64 and the final epoch were fixed before holdout evaluation;
there is no positive resampling or threshold search.

The training set combines the frozen baseline's 92,329 buffered rows / 197
positives with episode 0's 22,873 rows / 15 positives: 115,202 rows / 212 positives
in total. Neither head trains on episode 1. Both final heads were saved before
one comparison on the complete episode-1 holdout. The initial head reproduces
the earlier reference exactly. These are unmasked raw-head argmax counts.

| Head | TP | FN | FP | TN | Predicted positives | Precision | Recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial bounded weight 16 | 2 | 11 | 39 | 13,616 | 41 | 4.8780% | 15.3846% | 0.2856% |
| Head-only weight 16, epoch 20 | 3 | 10 | 95 | 13,560 | 98 | 3.0612% | 23.0769% | 0.6957% |
| Head-only weight 64, epoch 20 | 5 | 8 | 173 | 13,482 | 178 | 2.8090% | 38.4615% | 1.2669% |

The heavier head gains three true positives and 134 false positives over the
initializer. This tradeoff does not establish a better classifier or better
play. The holdout has only 13 positives and has been used for earlier comparisons;
it is not a historically untouched blind test. No game was controlled for this
probe, and neither auxiliary head is substituted into the ongoing online run.
Frozen movement weights also do not imply unchanged future gameplay when bomb
actions differ.

`verification.json` records finite values, optimizer states, every-row-once
passes, bitwise frozen-state checks, strict checkpoint reloads, and reconstruction
from the head-only artifacts. `provenance.json` binds the executed script,
production sources, inputs, and outputs to their hashes. `holdout-results.json`
contains full counts. The two full evaluation-only checkpoints and head/optimizer
states remain local; the consumed exclusive output directory must not be rerun.

## Failed online segment and audited continuation boundary

The first real online run, `online-bounded-w16-v1`, failed while resuming after
iteration 84. Its exit marker records code 1 and
`NotInStage('the game left the stage while resuming')`; cleanup verified a pause
at raw clock 40. This is a failed segment, not a completed 96-iteration run.
`finish_updates()` prints the iteration and stages its checkpoint before resume
verification and atomic publication, so the last printed number is insufficient
as a recovery boundary.

Actual checkpoint loading and restoration establish:

| Artifact | DAgger iterations | PPO iterations | Adam steps per actor parameter | Status |
| --- | ---: | ---: | ---: | --- |
| v1 `latest.pt` | 83 | 0 | 1,328 | Published, approved resume source |
| v1 `.latest.pt.pending` | 84 | 0 | 1,344 | Unpublished; retained but excluded |

The published checkpoint SHA-256 is
`ed719c187e7c7e3c2717f8b90f64179efdb86e83cf59459d18cb442a9657119c`.
Its buffer retains the 22,873-row episode-0 seed and 83,889 online rows, for
106,762 rows. The failed segment collected 1,024 additional rows for provisional
iteration 84; both these rows and its optimizer update are rolled back by resuming
from the published artifact. The original segment wrote no
`protected-after.json`. Fresh audit observations instead compare the three
protected checkpoint hashes with its retained `protected-before.json`; all match.

The original exception did not capture its failing scene. A transient UNKNOWN
loading scene is a supported possibility, not an established cause of that
particular failure. Commit `686e183` makes the already-released resume tap poll
through UNKNOWN or missing snapshots within a fixed loading deadline. Explicit
MENU and Retry confirmation remain failures, stale UNKNOWN snapshots cannot
prove success, and observed run-over pages latch terminal waiting even if their
coarse scene is UNKNOWN. Errors now include scene, screen, counter, and snapshot
context. The complete Python suite passes 599 tests after the independent review
correction (`test-python-resume-loading-final.log`). No memory address or offset
was added.

The authoritative stopped-segment receipt is
`online-resume-audit-v2/corrected-1/published-v1.json`, SHA-256
`ca9bab3b14af5b70fa9d6f67c339787aee7255cf020fa0c48a3aef11790a472b`.
An earlier receipt remains preserved and explicitly superseded. The corrected
validator passed 40 no-game tests and independent read-only reviews; its
`validation-summary.json` also binds the final validator and stronger terminal
reprint checks. It verifies ordered one-to-one rollout boundaries, fixed paused
and terminal counters, permitted curriculum corrections, all seed fields and
retained buffer prefixes, individual Adam states, and restorable Python/DAgger
and Torch RNG states. Torch validation uses an independent generator and leaves
global RNG unchanged. Checkpoint provenance binds the old source bytes rather
than requiring them to equal the repaired environment.

Natural sampler replay for published iterations 1–83 uses each ledger-verified
buffer length and matches the saved iteration-83 RNG. It identifies 198,801 online
row draws, covering 63,223 distinct retained online rows; 20,666 retained online
rows were never selected. This proves index selection, not that every online row
was trained on or that floating-point gradients were independently reproduced.
The provisional iteration-84 RNG is checked separately and excluded from this
published sequence.

Continuation uses `online-bounded-w16-v2` and the real `--resume` API, with no
`--initialize` or `--demonstrations` reload. It restores model, Adam, buffer,
curriculum, and RNG from published 83, then targets total iterations 84–96 in a
new title-started Easy/Reimu-A game. These are two separate game segments. The
wrapper binds the corrected receipt path and hash, archives its helper and
production sources, and retains protected hashes even on failure. The existing
curriculum gates are unchanged; a nominal PPO budget is not evidence that PPO
ran. Final completion and candidate performance require the later final audit
and three complete deterministic model-controlled cases.

The fresh setup also exposed a pause-Quit confirmation missing from the earlier
UI description. Selecting and reading back Quit cursor 1 opened `Really?` with
`No` selected, leaving the game paused. Explicitly moving to `Yes` returned to
the title. The failed preparation, retained-lock inspection, and successful
recovery are preserved separately; no training artifact was overwritten.
`docs/game-ui.md` records the measured path in commit `c549ed5`. The new setup's
weapon image was visually verified before its numeric initial-state checks.

## Completed two-segment DAgger continuation

The real continuation finished iterations 84–96 in 307.068 seconds. Its exit
record is code 0, error null, cleanup-error null, and protected-error null;
cleanup verified a pause at raw clock 5,502 and released the controller lock.
The exclusive final audit then succeeded with status
`verified_two_segment_dagger_budget_exhausted_ppo_skipped`:

| Field | Verified result |
| --- | --- |
| Final checkpoint | `online-bounded-w16-v2/latest.pt` |
| Checkpoint SHA-256 | `4505db7c72e9f7550d0e57b33667585fa70a100ed36a8e17d4a50737d009e355` |
| Audit receipt | `online-bounded-w16-v2/verified-online.json` |
| Receipt SHA-256 | `f4ff28059651fa49bd5ee206fbe53c8be9034d2deeb716235a879e131646bb41` |
| Published training state | iteration 96, DAgger 96, PPO 0, phase `dagger` |
| Adam step per actor parameter | 1,536 |
| Actor parameters changed since published 83 | 52 / 52 |
| Retained buffer | 120,074 / capacity 150,000; no eviction |
| Seed / retained online rows | 22,873 / 97,201 |
| Online rows from v1 / new v2 | 83,889 / 13,312 |

All 11 fields of the complete 106,762-row restored prefix remain bitwise
identical. Model and optimizer tensors pass finite/shape/dtype checks; the
untrained critic retains its initial bits and has no Adam state. The final
receipt binds each segment's own sources and exact ordered rollout boundaries,
real checkpoint and optimizer restoration, sampling RNG at both 83 and 96,
and unchanged hashes of all three protected models. It does not merge the two
physical games into one trajectory or admit the failed provisional 84.

Across the 96 published iterations, natural replay identifies 393,216 total
row draws: 151,769 seed and 241,447 online draws. The online draws cover 73,717
distinct online rows; 23,484 retained online rows were never selected. Only 100
online draws contain a positive teacher bomb action; these include repeats and
are not 100 unique emergencies or successful bomb activations. Seed samples
are not online teacher execution. This remains index-selection evidence rather
than an independent numerical replay of the optimizer's gradients.

The default curriculum did not pass. The trainer explicitly reported that the
DAgger budget ended without starting PPO, and the verified state is not PPO-ready.
The 60,416 warmup-sample counter stopped accumulating once its requirement was
met; it is not the total online collection count. The final loss and moving
pre-update validation are not independent gameplay tests. This checkpoint is a
frozen evaluation candidate; promotion requires the complete three-game comparison.

## Complete online-candidate comparison: regression

All three `controlled-online-w16` cases used the frozen iteration-96 checkpoint
above, passed the same visual and numeric fresh-title checks as the baseline,
and ended naturally in game over. Every prepare/run exit is 0 with null errors,
verified cleanup, and released locks. Each launch binds the same final-audit SHA.
No pilot, teacher rollout, step-limited episode, or failed attempt enters the
exclusive `controlled-online-comparison.json` publication.

| Candidate case | Score | Observed counter frames | Steps | Bomb requests | Observed life decreases / increases |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled-online-w16-1 | 341,972 | 6,249 | 6,222 | 0 | 3 / 0 |
| controlled-online-w16-2 | 330,189 | 6,646 | 6,606 | 1 | 3 / 0 |
| controlled-online-w16-3 | 339,928 | 7,345 | 7,314 | 0 | 3 / 0 |
| Mean | 337,363 | 6,746.67 | | | |
| Median | 339,928 | 6,646 | | | |

Mean score is **29.14% lower** than the baseline's 476,112; mean observed frames
are **10.21% lower** than 7,514. Median observed frames are higher than the
baseline's 6,258, so the frame result is not uniformly worse across summaries.
All three candidate scores are below all three baseline scores. With only three
unpaired games per model and no verified game RNG seed, this is an observed
regression in this comparison, not a statistical-significance claim.

Combined candidate teacher bomb confusion is TP 0, FN 39, FP 1, TN 20,102, with
one bomb request in total. The baseline totals are TP 0, FN 12, FP 10, TN 22,355,
with ten requests. These decisions arise on different state distributions;
repeated FN cannot be counted as independent emergencies, and requests do not
prove successful use. The bomb behavior motivates a frozen-head diagnosis but
does not establish the cause of the score regression. The original baseline's
first cleanup-metadata limitation remains explicitly represented in the report.

The candidate is **not promoted**; protected checkpoints remain unchanged.
Completing the online updates and their audit establishes training lineage,
not model improvement. Further work must preserve this negative result and
separate diagnosis and a new candidate's complete real-game comparison.

Before publication, independent review found three local-tool validation gaps:
Python optimization removed assertion gates, launch checked visual acknowledgement
without its configuration values, and signed/non-integer counts could satisfy
aggregate equations. The tools now use explicit exceptions, exact Easy/Reimu-A
configuration checks, and integer/nonnegative count validation before equations.
The correction review exercised both compilation optimization modes, each with
110 comparison rejection cases, 19 launch rejection cases, and three positive
controls. Real baseline JSON still aggregates to 476,112 / 7,514. Those tests
mock model hashes, image stat, file outputs, and process creation; they do not
substitute for the actual case hashes, captures, and terminal/cleanup evidence.
`formal-tools-review-v1.json` binds the reviewed tool hashes and review records.

## Frozen diagnosis and fixed offline coverage fork

The independent `post96-bomb-diagnostic-v1` experiment preserved both input
checkpoints and all labels. Its 120,074 stored rows contain only 65 teacher
bomb-positive rows: 15 seed and 50 online. Of the online positives, 37 were ever
sampled and 13 were never sampled. Across all 1,536 natural minibatches, 1,361
contained no bomb positive. The 185 positive draws comprise 85 seed and 100
online draws; repeats remain repeated labels, not independent hazards. Actual
`beta=1` execution used the teacher throughout the online collection; learner
predictions were recorded alongside it, without collecting a learner-controlled
trajectory. Neither sparse sampling nor that distribution proves the cause of
the observed score regression.

At the final moving pre-update five-rollout gate, preferred agreement was
68.5547% against 80%, danger-safe agreement was 98.3725% against 95%, and bomb
recall was 0 against 90%. Its 5,120 rows included only one bomb positive against
the required support of 20. These historical predictions do not independently
evaluate the final frozen model. Default gate thresholds remain unchanged;
no switch to a fixed schedule is used to claim PPO readiness.

The complete historical episode1 still contains 13,668 rows and 13 bomb
positives. Frozen raw predictions, without a deployment mask, are:

| Model | Movement accuracy | Bomb TP / FN / FP / TN |
| --- | ---: | ---: |
| Offline initializer | 71.8393% | 2 / 11 / 39 / 13,616 |
| Online96 | 77.1071% | 0 / 13 / 6 / 13,649 |
| Fixed coverage fork | 77.2900% | 1 / 12 / 8 / 13,647 |

This episode has already been inspected repeatedly and used in historical
model selection. It is not a new independent holdout, and 13 related positive
rows do not justify choosing another weight, threshold, epoch, or checkpoint.
Raw and availability-conditioned results are kept separately in the diagnostic.
Its source supplement explicitly records that direct identity captures for
`training/trajectories.py` and `training/pretrain.py` came after inference; they
match the archived sources and the final-audit source manifest already hashed
by the primary diagnostic, rather than a fabricated pre-run capture.

The subsequent `post96-coverage-pass-v1` configuration follows the proposal
fixed before that diagnostic's inference. The real pretrain CLI loaded both
weights and stored buffer from online96, keeping weight 16, learning rate 0.0001,
batch 256, and seed 1729. CPU Torch/intra-op, inter-op, OMP and MKL were all 1. It made one
natural no-replacement pass of the CLI's 93,450-row training prefix, including
50 positive rows: 365 full batches and one batch 10, exactly 366 updates. The
26,624-row suffix with 15 positives was reserved, not trained by this pass; it
already participated in historical online fitting and is not fresh validation.
Coverage here does not mean all 120,074 rows were traversed for optimization.

The fixed candidate is
`post96-coverage-pass-v1/candidate.pt`, SHA-256
`bc7ae5a254c32f7dde26945645ba9c617af7b8553fbaf80128260d96b27351db`.
The production CLI, launcher and shell exited 0. Real checkpoint loading,
finite parameters/Adam/checked forward outputs, all 52 changed actor/shared
state tensors, and six bitwise-unchanged value-head tensors were verified.
Changed shared features can still change value outputs. Adam began empty and
ended at 366; the saved checkpoint has iteration 0 and `training_state=None`.
This is an evaluation-only offline fork with a fresh optimizer, not restored
DAgger 97 or any PPO update. Its partition and optimizer reset also differ from
continued natural DAgger, so this is not a causal single-factor ablation.

The historical episode received one descriptive raw inference pass for this
candidate, producing the table above; no parameter or checkpoint selection
followed. All 54 input/source identities, the source checkpoint and three
protected models remain unchanged. Logs, exclusive execution/exit records,
parameter verification and a 62-artifact hash audit are retained. No additional
game frames were collected by training. Formal initializer and coverage-fork
comparisons use separate newly collected three-case sets; earlier games and
the exploratory initializer pilot cannot be substituted into them.

Independent read-only review `bg_mxc9kxyd_6e76fa70` found no P0-P2 issue after
checking actual checkpoint ZIP parameters/Adam, labels/terminal boundaries,
all 366 trace entries, source and artifact hashes, raw CLI logs and operation
scope. It did not re-run training or holdout inference. Separate source review
`bg_mxc9ao3f_553fcca6` verified teacher control and curriculum gates: changing
`--bomb-fraction` resamples whole rows and changes movement/safety/bomb priors,
not just positive exposure; restored runs keep the saved sampling/weight
configuration. A different sampler would require an explicit new offline fork,
not a misleading resume override. No such additional experiment is reported
as executed here.

## New three-game initializer recheck

A separate plan fixed three new games of the selected offline initializer,
SHA-256 `dc797d7971499ba732b474c8e447634e785f7cc7ee336d5ff483bd56a916ba59`,
before any of them started. The five shared tools stayed identical to that
plan. The old 929,826-point pilot, teacher rollouts and online96 games are
excluded. Every new game independently repeated the same fresh-title
Easy/Reimu-A setup, paused raw clock120, score0/power0/lives2/player(0,400),
with no step cap.

| New initializer case | Score | Observed frames | Steps | Bomb requests | TP / FN / FP / TN |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled-initializer-w16-1 | 363,022 | 6,795 | 6,726 | 1 | 0 / 18 / 1 / 6,707 |
| controlled-initializer-w16-2 | 387,629 | 7,624 | 7,591 | 3 | 2 / 25 / 1 / 7,563 |
| controlled-initializer-w16-3 | 654,239 | 11,569 | 11,520 | 3 | 2 / 22 / 1 / 11,495 |

All three reached complete `game_over`, exited 0, recorded `cleanup_error:null`
and released the lock. Their mean score is **468,296.6667**, or **1.6415% below**
the frozen baseline's 476,112 and 38.8109% above online96's 337,363. Mean observed
frames are **8,662.6667**, or **15.2870% above** the baseline's 7,514. Medians are
387,629 points and 7,624 observed frames. These are distinct score and survival
measurements: longer observed survival does not establish a scoring gain.

Aggregated teacher decision confusion is **TP 4 / FN 65 / FP 3 / TN 25,765** with
seven bomb requests; neither four TPs nor seven requests proves successful
activation. Observed adjacent-snapshot life decreases/increases total 9/0,
again event lower bounds. The teacher labels come from each model's own
visited states, so confusion totals are not matched hazard comparisons.

The exclusive `initializer-recheck-v1/comparison.json`, SHA-256
`6d8a51d422c23b4589cacd10f01b1c45d341b8cabe1de590fd92bbd032e6aa51`,
recomputed all nine complete cases. Its baseline/online96 summaries match the
preceding report field-for-field, and that report's frozen SHA remains unchanged.
The three-case initializer plan SHA-256 is
`8a207f6b1ee276e523c1f25c5961a2141951f570be0b801be5754174a88dbb96`.
The one legacy baseline cleanup-metadata limitation remains visible. All frame
counter/reset, request-count, nonpaired RNG and small-sample limitations above
still apply. The initializer had already been selected using historical
results; these three new games are a follow-up, not blind selection evidence.
Neither the high pilot nor this near-baseline mean establishes a stable
improvement. The protected baseline remains unchanged and is not replaced.

Independent review `bg_mxca2a2f_39f01dd9` recalculated the raw results, checked
18 static screenshots and all plan/source/start/terminal/exit bindings, and
found no P0-P2 issue. Its receipt is
`initializer-recheck-v1/independent-review-v1.json`; the reviewer did not re-run
any game, comparison, training or holdout inference. `git diff --check` passed.

## Complete three-game coverage-fork comparison

The fixed coverage candidate was evaluated in its own three new, complete
Easy/Reimu-A games after the initializer comparison had been published. Plan
`coverage-recheck-v1/plan.json`, SHA-256
`33eb6760485b6fc4df0d5dd4532a97c256e4ffc7b497c8dc5053bed016727d4f`,
bound the candidate, six frozen tools, nine training receipts and both previous
comparison hashes before play. Reused `initializer_plan` metadata keys point
to this coverage plan; the actual launch command and loaded model identify the
coverage candidate, not the initializer. Each game again began from a fresh
title, checked Easy/Reimu-A and paused raw120/score0/power0/lives2/player(0,400),
without a step cap.

| Coverage case | Score | Observed frames | Steps | Bomb requests | TP / FN / FP / TN |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled-coverage-w16-1 | 371,508 | 6,054 | 6,021 | 0 | 0 / 8 / 0 / 6,013 |
| controlled-coverage-w16-2 | 407,111 | 7,072 | 7,033 | 1 | 1 / 60 / 0 / 6,972 |
| controlled-coverage-w16-3 | 607,130 | 7,579 | 7,529 | 0 | 0 / 19 / 0 / 7,510 |

All reached complete `game_over`, exited 0, recorded null error/cleanup error
and released the controller lock. Aggregate bomb confusion is TP 1 / FN 87 / FP 0 /
TN 20,495 with one request. The 60 FNs in the second case are decision-level
misses, not evidence for 60 independent danger events. Observed life changes
again total decreases 9/increases 0 as lower bounds, not exact event counts.

The four exploratory three-game summaries, retaining their distinct games:

| Model | Mean score | Mean observed frames | Median score | Median observed frames |
| --- | ---: | ---: | ---: | ---: |
| Frozen baseline iteration1184 | 476,112 | 7,514 | 396,965 | 6,258 |
| Offline initializer | 468,296.6667 | 8,662.6667 | 387,629 | 7,624 |
| Online DAgger96 / PPO0 | 337,363 | 6,746.6667 | 339,928 | 6,646 |
| Fixed offline coverage fork | 461,916.3333 | 6,901.6667 | 407,111 | 7,072 |

Coverage's mean score remains **2.9816% below baseline**, and its mean observed
frames are **8.1492% lower**. Against online96, those means increase 36.9197% and
2.2974%; against the initializer, they decrease 1.3625% and 20.3286%. Its median
score/frames exceed baseline medians while its means remain below; neither
statistic alone establishes a stable improvement. The fork scored above
online96 in this set of games, without an isolated causal claim about coverage.
It did not beat the frozen baseline's means and is **not promoted**.

The exclusive `coverage-recheck-v1/comparison.json`, SHA-256
`9a51ce328b5035ddc874debb72a13a024e14bfba165180b5e29365f9dd589baf`,
recomputed all 12 raw complete cases, matched both preceding summaries and
verified their original hashes. It preserves the legacy baseline1 cleanup
limitation and frame-counter/reset, request-count and life-count boundaries.
Four models now reuse the same three historical baseline games: this is
exploratory screening, without verified RNG pairing, statistical significance
or proof of stage/seed stability. No protected checkpoint is replaced, and
this evaluation-only fork still contributes zero PPO updates.

Read-only acceptance `bg_mxcaegeu_6ef6eb74` found no P0-P2 issue after auditing
all 12 raw cases, independently recomputing the four summaries, inspecting 18
new-case images and checking six frozen tools, nine receipts, actual checkpoint
commands and final documentation. Together with the earlier fixed-training and
834-scenario adapter reviews, its attestation is retained in
`coverage-recheck-v1/independent-reviews-v1.json`. The audit performed no new
training, inference, checkpoint load, comparison publication or game operation.
`git diff --check` passed.

## Teacher observability: confirmed reset mismatch, unproved label impact

Independent read-only research `bg_mxca7xpi_3084d675` found a concrete mismatch
between the teacher cooldown and encoded bomb history. `EvasivePolicy` treats
any lives increase as a restarted run and clears its cooldown; the adapter and
demonstration loader instead retain allowed-request age until an explicit
trajectory reset. The existing seed has BOMB at step 15972 followed by lives
0 to 1 at step 16012. Its already published frame histogram bounds the 41
transitions by at most 206 observed frames, below the 240-frame cooldown. The
next annotation can therefore clear only the teacher's state. The primary
cross-checked those source paths and existing JSON windows without a new data
scan or model execution.

This is a state-representation gap, **not proof of erroneous stored positives
or the cause of current FN**: all 65 audited positive labels satisfied encoded
availability. Separately, coverage case1's zero requests leave bomb age None,
so its 8 available teacher-positive misses cannot be attributed to deployment
mask suppression. They still do not establish eight independent danger events.

The full source/evidence review is retained at
`post96-teacher-observability-v1/REPORT.md`, SHA-256
`1ca700b8fa658d8bd33de6721d0eee2794f0b1f34e0f54e6e7e6a97a668d5f41`.
It distinguishes raw from masked predictions, teacher-best-movement bomb labels from learner-action risk,
seed action copies from historical online predictions, and teacher-controlled
states from ignored-bomb learner continuations. It found no general label
one-step shift or verified hidden future input; possible clipping/latency
limitations remain unproved. A minimal explicit-episode-reset correction is
being scoped separately. No source, dataset, label, model, threshold or gate is
changed by this research, and it does not modify the fixed sampling experiment.

## Prospective equal-budget sampling and fresh-baseline follow-up

Before any sampling `prepared`, `arm-A`, `arm-B`, or `description` stage existed,
the primary exclusively published
`sampling-pair-live-preregistration-v1.json`, SHA-256
`9e2c96f8f0476dfa764e4bdc9dcaa5d092fa7e3ffbfae78b8c71374122d9fc1d`.
This is a prospective design, not an executed training or game plan. The
sampling runner remains in static/mock review; no real model was loaded or
updated for the new pair at registration.

Both arms start separately from frozen online96, use the actual production
terminal-boundary split (93,450 training rows / 50 positives; 26,624 suffix
rows / 15 positives), and verify all 11 ordered row fields against that source.
A uses natural replacement sampling; B requests `bomb_fraction=1/256`, exactly
one positive per complete batch. Each receives 366 updates of 256 rows,
93,696 draws, with production imitation updates, fresh Adam and RNG seed1729,
lr0.0001, positive weight16, safe coefficient0.25, clipping0.5, and one CPU
thread. Source optimizer, curriculum and RNG are not restored. This compares
whole-row sampling distributions; it is not an importance-corrected variance
ablation. The previous without-replacement coverage fork is not arm A.

Only after both fixed candidates and their predetermined natural train/suffix
raw descriptions succeed and pass independent review will a new live plan bind
their actual hashes. Both arms are then evaluated; those raw descriptions do
not select an arm, epoch, threshold, game order or game count. Three newly
collected baseline1184 games provide the primary live reference. The fixed
nine-game order is `base1, A1, B1, A2, B2, base2, B3, base3, A3`, balancing each
model across the three temporal blocks and positions. All games use the same
complete fresh-title Easy / Reimu-A protocol as earlier controlled runs, with
no step cap and primary-agent-only game access. The baseline is the preserved
`baseline-iteration1184.pt`, SHA-256
`dc69219ed613f47893b06df7f0cd3294c52a9be806426a199dbdecd7cf46a480`.

The planned report includes all nine cases and each model's mean and median
score and observed frame-counter deltas; prior baseline results remain separate
historical references. This is exploratory n=3 per model with one training
seed. Balanced order does not verify game RNG or create paired trials, and it
does not establish significance, stable improvement or general causality.
Requests remain distinct from bomb activations, repeated FN from independent
dangers, observed counters from exact physical frames, and net life changes
from complete event counts. No model is promoted or curriculum gate relaxed
by this registration. The teacher lifecycle correction remains deferred until
the frozen offline pair is complete.

### Versioned pre-model planning correction

The first v1 plan stopped before any model/runtime stage: the unchanged blanket
`.lock` write ban rejected the evidence copy `source-snapshot/pixi.lock`.
Its `prepared/FAILURE.json`, partial snapshot and all 20 existing v1 files remain
preserved and SHA-bound in
`post96-sampling-execution-v2/v1-failure-preserved.json`; v1 was not retried.

The isolated v2 changes only the evidence-copy filename to
`pixi.lock.snapshot`, uses the same mapping during creation and verification,
and updates version paths and a focused regression check. The original
`pixi.lock` and all lock-file write bans remain intact. Runtime, metadata parser
and fixed protocol are byte-identical to v1. Focused independent review
`bg_mxcbg3ax_2e80002f` found no P0-P2 issue. Primary checks passed 29 normal /
29 optimized runner checks, 6 / 6 supervisor checks and six script compiles;
those checks used no real models or child stages.

Before any v2 stage, the primary exclusively published the path-only live
registration amendment `sampling-pair-live-preregistration-v2.json`, SHA-256
`3ce57b98e73f7a5889a04bb24ea4b0654ad97655bd6419b24a5b3a722e942f2f`.
It binds the original registration and preserved failure, replaces only the
A/B candidate output version paths, and retains the fixed training recipe,
nine-game order and reporting/selection rules.

The real v2 plan then passed and was read back before runtime execution:
`post96-sampling-pair-v2/prepared/plan.json`, SHA-256
`b1ae059b9ef1d2be439e9e4314b0d5c2f5b942168949ddb1b308433ea40b03d5`.
All 95 bound inputs were unchanged, including 52 production-source entries;
the actual small ZIP labels/end flags confirmed train93,450/50 and
suffix26,624/15. Only metadata and the four small label/end storages were
opened, with the features storage left inert. The lock snapshot matched the
original SHA. This validates planning and archive compatibility, not yet a
successful model update, checkpoint roundtrip or live result.

### Fixed-budget replacement-sampling pair: actual offline execution

Both v2 arms and the deferred description completed in three separate isolated
processes, with zero exit codes and matching PASS receipts. Each arm performed
366 complete 256-row updates: 93,696 draws per arm, 187,392 total. A used natural
sampling with replacement; B requested one positive per batch through the
existing sampler. These are eval-only iteration0 / beta1 checkpoints with
`training_state=None`; neither replaces the protected baseline or source.

The initial-state records were exactly equal, including every model tensor,
fresh empty Adam, seed1729 RNG state and ordered all-11-field split identity
`63177ede7cd7d37698b5e3003e02f5dc04aa8008a543d6a5d88d8691eceeba73`.
Both real production update/clip/save/load paths completed. Parameters and Adam
tensors remained finite; actor/shared weights changed while critic/value-head
tensors and their absent optimizer state were preserved. Both optimizer
roundtrips were exact. Unchanged critic/value-head tensors do not establish an
unchanged value function because shared encoders changed.

| Actual sampling | A: natural replacement | B: one positive per batch |
| --- | ---: | ---: |
| Positive-row exposures | 35 | 366 |
| Distinct positive rows covered | 29/50 | 50/50 |
| Batches with 0 / 1 / 2 positives | 332 / 33 / 1 | 0 / 366 / 0 |
| Distinct training rows covered | 59,111 | 58,949 |
| seed / online_v1 / online_v2 draws | 23,110 / 70,586 / 0 | 23,127 / 70,569 / 0 |

The primary streamed every paired sample/update log and independently
reconciled all 93,450 row-frequency entries per arm. Every returned row stayed
inside the train prefix and every B batch contained exactly one positive.
All 95 frozen inputs and 29 stage artifacts were rehashed. The primary audit is
`post96-sampling-execution-v2/primary-evidence-audit.json`, SHA-256
`66067dd333e136a1dbd5e6419554a408bc83c29994c0d6a919fc49461df28919`.
Full numerical execution and roundtrips were verified; final peak memory was
not instrumented, so no numeric peak is asserted.

After both checkpoints were frozen and reloaded, the predeclared natural full
train/suffix raw unmasked argmax descriptions were:

| Description | A | B |
| --- | ---: | ---: |
| Train bomb TP / FN / FP / TN | 20 / 30 / 51 / 93,349 | 50 / 0 / 386 / 93,014 |
| Train movement accuracy | 77.6244% | 77.6875% |
| Suffix bomb TP / FN / FP / TN | 3 / 12 / 13 / 26,596 | 10 / 5 / 82 / 26,527 |
| Suffix movement accuracy | 75.7700% | 75.6761% |

The suffix has historical fitting exposure; it is not independent fresh
validation. This fixed result shows the existing sampler's combined prior
change: B increases raw positive recall and false positives together. It
resamples complete rows, including movement and safe-set targets, with the
production weighted-CE denominator and no importance correction. It is not a
pure variance ablation, and repeated rows do not add independent danger
scenarios. Historical episode1 was neither read nor inferred. No budget,
threshold, epoch or candidate selection changed from these descriptions.

The description result SHA-256 is
`db152a997c002e9ba17a418c69ed5b8f18d7adef4f607aa4c5e9842676de5c59`.
The frozen candidate hashes are:

- A: `7277909a72d89377640e5005ae34967c25acf7926a059972527f608134d6cc6b`.
- B: `2f51f4865d9e14502a42d2c7958485213ad38d7b9f35863f0e38d16dbb4c2009`.

Independent read-only review `bg_mxcbqevr_3b436f02` found no P0-P2 issue.
The reviewer separately rehashed all 95 inputs, 58 source snapshots, 29 stage
artifact entries and 20 preserved v1 files, and streamed all 732 paired
sample/update records. It also reconciled RNG chains, losses/denominators,
Adam steps, clipping relations, tensor-group summaries and all raw descriptive
rates. This checked record integrity and consistency without loading a model,
reconstructing tensors, rerunning inference or touching the game. The bound
review receipt is `post96-sampling-execution-v2/independent-reviews-v1.json`,
SHA-256 `f076055a5b727eebc4a06ddbd70b7ed3ece7f30f95fbb7fa14be6aec6fa19913`.

Both candidates remain scheduled for the same preregistered nine-game fresh
baseline comparison. These offline descriptions establish neither score
improvement nor PPO readiness, and no candidate is promoted.

### Sampling-pair live adapter and actual plan

The original worker preparation was preserved as 14 hash-bound files before
synchronization in `sampling-pair-live-preparation-before-v2-sync/`. The new live
adapter now points to upstream sampling v2, pins its exact six source files and
uses the same root-lock snapshot mapping. The six earlier frozen game tools
remain byte-identical. The local first live version remains
`sampling-pair-live-v1`; its version number is independent of upstream v2.

This compatibility work happened after offline descriptions were inspected.
The adapter binds both the original prospective scientific registration and
its pre-training path-only v2 amendment by their existing SHA values. It checks
unchanged scientific fields and order, and does not claim that later adapter
edits were a new blind registration. Neither offline recall nor FP counts were
used to select an arm or change the nine-game protocol.

Source-only compilation bypasses stale frozen-tool bytecode. The adapter rejects
preloaded project/runtime modules and standalone/package/archive bytecode, then
sets an exclusive empty cache prefix inherited by the unchanged child launcher.
A separate environment inspection found the installed editable importer had
auto-rebuild enabled. The adapter now uses that importer's existing
`SKBUILD_EDITABLE_SKIP` marker to reuse the already built extension in parent
and child. All five installed Python files match the frozen production sources;
the imported native extension matches the protected upstream input. A controlled
import check constructed no Session/Env, connected to no game, wrote no bytecode
and invoked no build subprocess. No environment install/resolve was run.

Final stdlib selftests pass 40/40 normally and 40/40 with `-O`, including the
actual installed helper's pre-lock/pre-build marker return and the unchanged
two-field import-boundary receipt contract. Both modified Python files compile.
The actual library-tree sourceless-bytecode scan passed. Independent reviews
`bg_mxcc1svv_8475e67f` and final follow-up `bg_mxcceh7p_bd96be54` found no P0-P2
issue in the final adapter, protocol, tests and documentation. The final adapter
SHA-256 is `b743f44f9865ba950e7ffead097cd76afb452b51501debe6c8608ff163cd8973`;
its independent source-review receipt SHA-256 is
`a3a1fc467815fadd5c00d929a5a42deea2660d1ebf926c8afd5c7a54825193c4`.

The actual live plan was created exactly once and read back through its complete
real-input gate, without loading a model or connecting to the game:
`sampling-pair-live-v1/plan.json`, SHA-256
`064b11cd5a3b6929ac2e0b47249adf1b8a8d21962a34ed4e5cb9d0668896c807`.
It binds 199 evidence files and seven exact game-tool/adapter snapshots, the
original baseline, both frozen v2 candidates and their shared split identity.
Order remains `base1,A1,B1,A2,B2,base2,B3,base3,A3`. All nine labels were unused,
there was no controller lock or failed-plan marker, and the main-agent readback
imported no game or model runtime. Independent actual-plan review
`bg_mxcckjmk_872f0837` separately verified all 199 evidence identities
(1,373,615,805 bytes), seven snapshots and unchanged final source hashes, with
no P0-P2 finding. The main agent reviewed that result and exclusively published
`sampling-pair-live-v1/actual-plan-independent-review.json`, SHA-256
`2645c47936a905952091553a11d2a43bb20a60340b2207e0daac7c9539d6f6e2`.
The plan creation is consumed; no case had started at this checkpoint. Future
execution still requires each live image, fresh start, full ending and strict
cleanup gate; this preparation establishes no real-game result.

### Sampling-pair complete nine-game description

All nine cases subsequently ran exactly once in the registered order. Every
case began from a fresh title/Easy/Reimu/A configuration, independently checked
from its weapon image, and recorded the same initial raw counter 120, score 0,
power 0, lives 2 and player position `(0, 400)`. Every case reached `game_over`
without a cap. All prepare/run exits were zero, both error fields were null,
cleanup reported `outside_stage`/`game_over`, and the controller lock was released.
Production teacher code remained unchanged throughout these games.

Scores below retain the original snapshot `score` field; the game HUD displays
ten times that value. Frames are cumulative observed counter increments, not a
claim of exact physical survival frames. BOMB counts are requests.

| Order | Model/case | Raw score | Frames | Steps | BOMB requests | TP/FN/FP/TN |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | base1 | 413,908 | 7,765 | 7,586 | 4 | 0/8/4/7574 |
| 2 | A1 | 413,545 | 7,513 | 7,346 | 0 | 0/41/0/7305 |
| 3 | B1 | 503,320 | 10,227 | 10,080 | 5 | 1/3/4/10072 |
| 4 | A2 | 384,906 | 6,009 | 5,859 | 0 | 0/13/0/5846 |
| 5 | B2 | 763,108 | 15,932 | 15,724 | 8 | 1/9/7/15707 |
| 6 | base2 | 592,491 | 10,758 | 10,609 | 5 | 0/12/5/10592 |
| 7 | B3 | 734,233 | 17,969 | 17,816 | 9 | 2/3/7/17804 |
| 8 | base3 | 642,194 | 12,112 | 11,933 | 8 | 1/12/7/11913 |
| 9 | A3 | 590,287 | 11,578 | 11,413 | 3 | 1/4/2/11406 |

The primary comparison uses only these three new baseline games. Earlier
coverage results remain a separate historical reference.

| Model, n=3 each | Mean raw score | Median raw score | Mean frames | Median frames |
| --- | ---: | ---: | ---: | ---: |
| Protected baseline | 549,531.00 | 592,491 | 10,211.67 | 10,758 |
| A, natural sampling | 462,912.67 | 413,545 | 8,366.67 | 7,513 |
| B, one positive per batch | 666,887.00 | 734,233 | 14,709.33 | 15,932 |

Against the fresh baseline, A's descriptive mean/median score differences are
-15.76%/-30.20%, and its mean/median frame differences are -18.07%/-30.16%.
B's corresponding differences are +21.36%/+23.92% for score and
+44.04%/+48.09% for observed frames. These are three-game descriptions, without
verified game RNG pairing or a claim of significance or stable improvement.
Whole-row resampling changes movement, safety and bomb-prior exposure together;
this is not a pure variance ablation or proof of a bomb-head causal mechanism.

| Model | BOMB requests | TP/FN/FP/TN | Observed life decreases/increases |
| --- | ---: | --- | --- |
| Protected baseline | 17 | 1/32/16/30079 | 9/0 |
| A | 3 | 1/58/2/24557 | 9/0 |
| B | 22 | 4/15/18/43583 | 9/0 |

These confusion counts use feedback-dependent per-decision teacher annotations,
not independent crisis events or a common held-out state set. A request does not
prove bomb activation. Life differences are adjacent-snapshot net-change lower
bounds, not verified death/extend event totals. Every individual case recorded
three decreases and zero increases.

The frozen `compare` entry point ran once and produced
`sampling-pair-live-v1/comparison.json`, SHA-256
`14dd0f1295231163bb7b5feae10d4a6866318e2675a2a205c2d2eca1d101d07e`,
with status `DESCRIPTIVE ONLY; all nine complete`. Its 162 completion-evidence
entries are the nine sets of 16 case files and two sequence gates. The primary
agent independently rehashed all 162, matched the original JSON logs and result
projections, closed each frame histogram and confusion/request count, and
recomputed all group statistics and baseline differences. Its exclusively
created read-back receipt is `sampling-pair-live-v1/comparison-primary-audit.json`,
SHA-256 `14c3a4ab1c0c1b5ed9a48f90989c77800107bd2fb38dc44fbe733b8c174602b4`.
Independent final review `bg_mxceked1_9513390c` found no actionable P0-P2 issue.
It rehashed all 162 completion files (66,852,682 bytes), all 18 gates and their
1,233 predecessor/72 case-preparation identity references, 124 current/frozen
source bindings, and the three checkpoints plus protected baseline. Its 18
newly inspected images and the earlier reviewers' 36 cover all 54 case images.
The exclusive read-back receipt is
`sampling-pair-live-v1/comparison-independent-review.json`, SHA-256
`d2c03a4c1d8f5f90ec5d06dcaa887ebe8454a69d5ad03ca61c5492679fbf6fe6`.
The main agent reproduced the full normalized completion-manifest SHA-256
`7becae9f36a249fd87ecb489b36d8f62539380dbdfdef70ff5f9b2e4c916158c`.

One visual limitation remains: base3's end HUD reads 6,420,140, while its raw
result 642,194 corresponds to 6,421,940 HUD units. The main agent also inspected
the original image. Result and end capture were separate calls; the evidence
does not prove the cause of their difference. The snapshot result remains the
registered statistical input, identical to its complete-episode log record;
the screenshot is not exact independent final-score corroboration. Neither
record was rewritten, and the case was not repeated or substituted.

A primary receipt helper initially compared a normalized two-field identity
against a three-field identity containing `path`; it failed before writing the
receipt. That failed helper attempt is preserved in
`comparison-independent-receipt-check-failure-v1.json`. After correcting only
the read-only normalization check, all canonical hashes matched the independent
review. No scientific stage was repeated.

The protected `runs/ppo/latest.pt` still matches the original baseline SHA.
No candidate is promoted, no checkpoint is replaced, and the curriculum remains
DAgger96/PPO0 with `ready_for_ppo=false`.

### Explicit teacher lifecycle v2 after comparison closure

The nine-game evidence was closed and committed as `d774725` before applying
this separate fix. All six production and six test files exactly match the
previously isolated, independently read-only reviewed proposal. Application
and test evidence live under `teacher-lifecycle-fix-execution-v1/`; the prepared
`original/`, `proposed/` and patches remain unchanged historical materials.

`EvasivePolicy` no longer infers a new game from a life-count increase. The
loop accepts an explicitly registered zero-argument `on_reset` hook after a
successful `env.reset()` and before its first decision. A refused reset leaves
policy history and a resumable pause intact; a hook failure uses the existing
cleanup path and preserves the original exception. Automatic multiple capped
episodes with a registered independent-trajectory hook are refused before the
first reset. Callers without a hook retain decide-only/Fixed/Random behavior.

Evaluate and collect explicitly register the evasive reset hook. Collector
terminal/cap returns do not clear pending advice, cooldown or shooting phase;
a successful independent start does. Subsequent training episodes now reset the
environment successfully before resetting the teacher. One game keeps its
teacher across rollout/update, pause/resume, stage gaps and gained lives. Bomb
parameters and actual-action/elapsed-frame feedback are unchanged. Collector
teacher semantics advances only from
`bounded-observation-actual-feedback-episode-reset-v1` to `...-v2`; the schema-2
row format is unchanged. Existing datasets and checkpoint files are not
rewritten or relabelled, and the fix does not establish that historical labels
were wrong or explain prior false negatives.

The existing environment ran ten affected/neighbor test modules plus the
existing paused-reset refusal method: **225/225 passed**, with zero failures,
errors or skips. All 26 added/changed methods appear exactly once in the
execution log. The two-rollout/pause/resume/stage-gap regression passed its
`2 -> 3..14 -> 15` cumulative-frame assertions and its second-rollout BOMB
sequence of eleven false values followed by one true value. Imports used the
existing editable-build skip marker, `-I -B`, and a fresh empty pycache prefix;
no build/install/resolve or game use occurred. The unrelated full suite was not
rerun. The protected baseline hash and tested source bytes stayed unchanged.

`unittest.log` SHA-256 is
`ff2f896d47239cfe6ef102746af19e27d708b6bead0a5fbcb9fcb3465b4c1148`;
`unittest-result.json` is
`40c8edf25a8205528922bb69643c4a110005808a5b7bc20f5fd21e1af0bce94c`.
The main agent independently checked test IDs, all 26 changed-method selections,
exit records, source hashes and the still-empty cache directory in
`primary-test-audit.json`, SHA-256
`bdaf1d0c2768dff3e31609105db93f9b639b6bd2c9970020053740f1f67f42d8`.
These are fake-based regression results, not a new live model evaluation;
the completed nine-game comparison retains its frozen pre-fix runtime.

Two final independent read-only reviews found no actionable P0-P2 issues:
`bg_mxcfgjuq_4074c774` checked the six production files and necessary callers;
`bg_mxcfgxh4_614499b5` checked all six test diffs, fakes and execution evidence.
The main agent matched their twelve source hashes and four execution-artifact
hashes, and reproduced the exact equality between the 225 source AST test IDs
and the 225 unique executed IDs. The exclusively created, read-back
`teacher-lifecycle-fix-execution-v1/independent-review.json` has SHA-256
`f5e7a61a575dbde6321fb99ea1069dbb1e99d6b7cbe61187451c7bd399cc264c`.
No additional test run, real-game validation or candidate promotion is implied.
