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
reward. Raw game score and elapsed frames are primary outcomes. Runtime
multi-frame step histograms, teacher confusion counts, and observed life-count
changes are retained. Life-count changes are lower bounds on events, not exact
death/extend counts. The first controlled case used the older field names
`life_losses`/`life_gains`; they have this same observed-net-change definition.

Only the primary agent controls the game. Experimental controller processes
share an exclusive lock, release held input on exit, and verify a paused or
terminal state. A cleanup failure produces a failed exit and retains the lock
for inspection. Loading-time cleanup must not mistake an old terminal or pause
screen for a safe post-load state. Six no-game fake-session checks cover running,
terminal, stalled clock, loading with an old terminal, loading with an old pause,
and failed-cleanup lock retention. This protocol description does not claim a
completed candidate comparison or any real-game improvement.
