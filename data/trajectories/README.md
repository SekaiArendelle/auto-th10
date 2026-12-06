# Trajectory store

Keep reusable trajectory data here, separately from disposable experiment outputs
in `runs/`. Each dataset has its own immutable directory:

```text
data/trajectories/
  <dataset-id>/
    manifest.json
    records.jsonl.gz
    source-labels.tar.gz   # legacy imports only
    summary.json          # legacy analysis, when present
```

Choose a stable descriptive ID such as `th10-evasive-20261206-001`: producer,
collection date when known, and a unique run/revision suffix. Episode identity is
`(dataset-id, local-episode)`; legacy capture identity is `(dataset-id, source-id)`.
Keep the dataset directory name when relocating it; the manifest checks its ID.

Dataset directories are ignored by Git. Back them up independently; committing
this README does not back up the trajectories. A dataset can be copied to another
machine or storage root without its original collection/import directory.

## Package contract: version 1

`training/trajectories.py` defines the executable contract. `manifest.json` uses
schema `auto_th10.trajectory_dataset`, version `1`. It records:

- A dataset ID, kind, creation time in UTC, and the record schema/version.
- Producer identity (`kind` and `name`) and optional source metadata.
- Capabilities fixed by the record kind, including executed actions, bullet
  velocities, game frames and eligibility for the current supervised loader.
- An ordered file inventory with relative paths, roles, byte sizes and SHA-256
  digests. The records member also carries its row count.

Paths resolve within the package. An original absolute source path in metadata
is provenance only. Missing files, path traversal, symlinks, unsupported versions,
invalid JSON, mismatching hashes and incorrect record counts are rejected.
`manifest.json` marks a finished package; unfinished output is not a dataset.
Writers refuse an existing destination, including an empty directory. To revise
a dataset, create a new ID rather than changing a published package.

The payload is UTF-8 JSON Lines compressed with gzip: one JSON object per line,
without a header or blank lines. JSON numbers must be finite. No entity capacity
limit is applied during storage; feature encoders may impose their own explicit
limits when loading training examples. One records file per package is sufficient
for now. A future incompatible package or record format requires a new version;
readers must not guess how to upgrade it.

## Two record kinds

| Package kind | Record schema | Preserved evidence | Current use |
| --- | --- | --- | --- |
| `memory` | `training/dataset.py`, schema version 2 | Both complete memory observations, executed action, reward, terminal flag, elapsed game frames, local episode and step IDs | Explicitly selected action demonstrations and geometry analysis |
| `legacy` | `auto_th10.legacy_trajectory`, schema version 1 | Complete source scene, source ID/name, original byte and canonical scene hashes, source modification time and continuity diagnostics | Geometry/waypoint audit and coverage only |

For `memory`, each recorded action is the action that was executed. The existing
supervised loader treats an explicitly selected dataset's actions as preferred
labels. A producer name or a successful verification does not establish that the
producer is an expert. A learner's executed actions must not be described as
separate, unrecorded teacher advice. A future format carrying both will need an
explicit label contract.

Schema 2 preserves the integer action representation used by `auto_th10.Action`,
the memory snapshot's coordinates, and elapsed game frames rather than wall time.
A zero-frame transition is valid only when terminal. Each source is independently
validated for episode/step order and snapshot continuity before features are
constructed. Feature vectors, padding and model entity truncation are derived
training representations, not the stored evidence.

For `legacy`, **all source captures are stored**, including a repeated frozen
suffix. The normal analysis view can trim that suffix and recompute heuristic
continuity using its existing parameters. It does not delete evidence from the
package. Unknown source fields remain in `observed`. Missing actions, velocities,
score, power, lives, bomb labels and exact game timing remain unknown. Legacy
capabilities do not permit the current action-pretraining loader.

Legacy imports also include `source-labels.tar.gz`, containing only the original
label JSON bytes. Each member must correspond to one stored capture and match its
original SHA-256. Exact modification-time nanoseconds are preserved in the records;
TAR timestamp precision is not used as a game clock. This permits byte-level label
audits without retaining the original `thdataset` tree. Images, game binaries,
saves and localization files are outside this archive.

## Collect and import

Collect a script's complete episodes directly into a package (requires a running
game in a stage):

```powershell
pixi run python -m training.collect --policy evasive --episodes 3 --dataset data/trajectories/evasive-session-001
```

Omitting both output options generates a dataset directory under this store.
`--out FILE` retains the older exclusive JSONL output mode. An explicit step limit
can produce an incomplete episode prefix; it does not turn the prefix into a
completed episode.

Import an existing schema-2 JSONL or JSONL.gz without opening the game:

```powershell
pixi run python -m training.trajectories import-memory --source runs/teacher.jsonl --out data/trajectories/teacher-session-001 --producer evasive --producer-kind script
```

For an external model, use `--producer-kind model` and its actual producer name.
`--metadata FILE.json` can record model/checkpoint SHA-256, code revision/hash,
configuration, seed, declared difficulty/character, and collection conditions.
Keep unknown values unknown. Hash referenced model/config files when available;
a pathname alone is not a durable model identity. Store executables and model
weights separately from trajectory records.

Import the original legacy labels before discarding their source directory:

```powershell
pixi run python -m training.trajectories import-legacy --source thdataset-fsl-easy-lingmeng-2024-7-24 --out data/trajectories/legacy-20240724-fsl-easy-lingmeng --producer recovered-2024
pixi run python -m training.trajectories verify data/trajectories/legacy-20240724-fsl-easy-lingmeng
```

The importer verifies every source label, preserves its exact bytes, and refuses
to overwrite an earlier package. Previously trimmed legacy exports cannot restore
removed captures or original JSON bytes; migrate from the source label directory
while it is available. Source deletion is separate from import/verification.

## Read, combine and verify

Existing readers accept a dataset directory in place of a JSONL path. They still
accept bare schema-2 JSONL and JSONL.gz files. Legacy source directories remain
supported by their original audit interface.

```powershell
pixi run python -m training.trajectories verify data/trajectories/teacher-session-001
pixi run python -m training.pretrain --demonstrations data/trajectories/teacher-session-001 data/trajectories/teacher-session-002 --epochs 20 --out runs/pretrained/teachers.pt
pixi run python -m training.train --initialize runs/pretrained/teachers.pt --demonstrations data/trajectories/teacher-session-001 --checkpoint-dir runs/teacher-first
pixi run python -m training.coverage --legacy data/trajectories/legacy-20240724-fsl-easy-lingmeng --demonstrations data/trajectories/teacher-session-001 --out runs/coverage.json
```

Select datasets explicitly; no command recursively discovers and trains on every
folder in the store. A legacy package is rejected as a memory demonstration.
Input order determines aggregate order. Episode IDs are local to each source;
action and bomb histories reset between sources, including when both start with
episode 0. A recorded final prefix stays truncated. Whole recorded episode
boundaries determine the holdout split; separate sources need not share a wall
clock or a difficulty. Keep overlapping recordings out of train/holdout selections
when interpreting validation results.

The imitation buffer is bounded. Its reports distinguish source transitions from
retained and discarded samples; a full epoch covers retained training examples.
Pretraining from demonstrations and online training both expose
`--buffer-capacity` (default 100,000). For example, use `--buffer-capacity 300000`
to retain up to 300,000 transitions across selected demonstration sources. Offline
checkpoints record the source selection, fit parameters and retained/train/holdout
counts in their top-level `provenance`; their `training_state` remains `None`.
Choose capacity deliberately for a larger collection rather than assuming that
naming more datasets retains them all. Hashes identify the selected package manifests and their payload inventories,
or the original bytes for bare input files. They help reproduce data selection;
they do not measure teacher quality or policy performance.
