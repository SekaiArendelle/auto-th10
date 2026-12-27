# AGENTS.md — Developer Guide for `auto-th10`

Workflow, tooling, tests, and coding conventions for AI agents. Human-facing documentation is in
[README.md](./README.md); agent-layer design notes are in [training/README.md](./training/README.md).

## Reference

### Project layout

Windows-only project: separate Win32 C cores and CPython bindings for TH10 and TH11, with a shared policy
interface in Python. Keep game-specific data native until the Python projection.

| Path | Purpose |
|------|---------|
| `include/auto_th10/auto_th10.h` | TH10 public C API |
| `include/auto_th11/auto_th11.h` | Independent TH11 public C API |
| `src/th10/`, `src/th11/` | Game-specific Win32 implementations. TH11 addresses and offsets are in `src/th11/snapshot.c`. |
| `src/common/` | Private helpers shared by the two C libraries |
| `python/auto_th/` | Shared policy observations and environment protocol |
| `python/auto_th11/` | TH11 binding, raw types, session sampling, projection and environment |
| `python/auto_th10/_native.c`, `python/auto_th11/_native.c` | CPython bindings; each includes only its own public game API |
| `python/auto_th10/` | Python layer: `session.py`, `types.py`, `env.py` (observations and the episode lifecycle), `restart.py` (the key sequences out of a menu), re-exported by `__init__.py` |
| `tools/th10/th10ctl.c`, `tools/th11/th11ctl.c` | Command line drivers over the respective public C APIs — see [README.md](./README.md#manual-testing) |
| `docs/game-ui.md` | The game's menus and endings, screen by screen — read it before driving the UI |
| `tests/` | CTest and Python `unittest` suites — see [Testing](tests/README.md) |
| `benches/` | Synthetic benchmarks that require neither a game nor recorded runs |
| `training/` | Scripted policies, data collection, DAgger/PPO training, and model evaluation — see [training/README.md](./training/README.md) |
| `CMakeLists.txt`, `CMakePresets.json` | Build description and `dev`/`release` presets |
| `pixi.toml` | Toolchain and task definitions |

The game executable, its data files, saves, and localization patches are not part of this repository and must not be
added to it (`README.md`). Tests never need the game to be running; only manual verification does.

### Development environment

Windows only. Use [Pixi](https://pixi.sh/) for MinGW-w64 GCC, CMake, Ninja, Python 3.14,
scikit-build-core and clang-format. Do not install a separate compiler, CMake or Python.

## Mandatory rules

- **Git writes require explicit human instruction.** Do not stage, commit, push, open PRs/issues, or perform other
  repository/remote write operations without it.
- **The git index is human-owned shared state.** Leave unexpected staged changes untouched; mention them in the final
  report without treating their presence alone as a blocker.
- **Stop and report misguided requests.** For false premises, wrong directions, or incorrect changes, give concrete
  evidence (paths, code, tests) and propose a correction. Do not silently comply or reinterpret the request. If only
  the approach is unclear, proceed or ask a focused question.
- **Never invent memory addresses or offsets.** Every address in `src/th10/internal.h` and every offset in `src/th10/snapshot.c`
  was verified against a running `th10.exe` 1.00a. New ones have to be verified the same way and their comment has to
  say how, or how they were found (see [C conventions](#c-conventions)).
- **Verify code changes.** Run the affected build and tests; inspection alone is not verification.

## Workflow

1. **Code** — Follow [Coding conventions](#coding-conventions). Keep the change focused.
2. **Format** — Check only the lines you changed; see [Formatting](#formatting).
3. **Test** — Iterate with focused tests, then run the full suite before submitting code. See [Verification](#verification).
4. **Review** — For substantive changes, follow [Independent read-only review](#independent-read-only-review).
5. **Report** — Follow [Submission](#submission), subject to the [Git restrictions](#mandatory-rules).

## Coding conventions

### General

- Follow the existing style and structure of the module you touch.
- Keep related declarations, helpers, fixtures, and assertions together; reorder only for dependencies or clearer
  structure.
- **Deduplicate shared knowledge, not matching text.** Extract only when a clear name and contract justify coupling
  the call sites. Keep copies if the abstraction needs extra flags or parameters just to accommodate them; reconsider
  at a third instance or when all copies need the same change.
- Preserve current behavior unless the change intentionally updates it.
- Add or update tests when behavior changes. Extend the existing suites rather than adding a new framework.
- Avoid comments and documentation that merely repeat code. Explain intent, constraints, tradeoffs or API purpose.
- In hot paths, reuse invariant computations only when mutation or aliasing cannot invalidate them. Keep expensive
  conditional work conditional. Share snapshot-wide calculations across candidate actions where practical.
- Distinguish measured values from tuning choices. For empirical parameters, record the evidence and its scope;
  for heuristics, explain the tradeoff rather than presenting them as game mechanics.
- Prefer local state and explicit dependencies. Eliminate unnecessary state first. Return values directly or use
  output parameters where appropriate; do not bundle unrelated dependencies into a catch-all context.

### Lifetimes and ownership

A resource has one owner, which constructs and releases it.

- **Owners construct their resources.** An owner builds its session, process handle, or stage clock and releases it
  through `th10_close`, `Th10Env.close`, or `tp_dealloc`. Do not inject prebuilt owned resources or add `_owns_session`
  flags. Tests patch the constructor the owner calls; see `make_environment()` in `tests/python/fakes.py`.
- **Ownership transfer invalidates the old holder.** In C, assign the pointer to the new holder and set the old one to
  `NULL` at the transfer site. Callers track their own pointer state.
- **C destruction follows the storage lifetime.** Call `th10_close()` once: it frees the session, and the pointer is
  invalid afterward. It does not clear the caller's variable. `th10_snapshot_destroy()` may be repeated because it
  empties the caller's struct without freeing that struct. No session-move helper is needed.
- **Python `close()` is idempotent; reuse raises.** `Session.close()` and `Th10Env.close()` return early when already
  closed. Other operations on a closed owner raise `SessionClosedError` or a clear `RuntimeError`; the binding checks
  this through `ensure_open` in `_native.c`.
- **Release input where it was injected, on every exit path.** `step()`, `stop()`, and `close()` release held input,
  including on exceptions. `restart.tap()` pairs release with press so an interrupt during the hold cannot leave a
  key down.

### C conventions

C17 throughout. Keep all targets warning-free.

- Prefer automatic storage, including for local constants. Avoid mutable globals and function-local statics.
  Shared immutable tables and verified addresses may use file-scope `static const`.
- Pass small scalar inputs by value. Use pointers for borrowed objects and output parameters.
- Pass caller-owned callback state through user data. If an API has no context parameter, minimize shared state
  and document its lifetime and synchronization.
- **Public API naming and shape** – public symbols carry the `th10_` prefix, types are `th10_something`, enum members
  are `TH10_SOMETHING`, internal helpers are `static` and unprefixed. `include/auto_th10/auto_th10.h` is a C header
  that is also consumed by C++: keep the `extern "C"` guard and include guards (`AUTO_TH10_..._H`).
- **Errors travel in tagged results, not in globals.** A fallible entry point returns a `th10_*_result` struct with a
  `tag` enum and a `value` union carrying the details (see `th10_open_result`, `th10_input_result`,
  `th10_snapshot_result`). Add a new tag member instead of overloading an existing one, and put input validation
  failures in the tag list too (`TH10_*_INVALID_ARGUMENT`, `TH10_*_INVALID_SESSION`).
- **Enum switches.** Omit `default` for exhaustive matches, including result tags, so GCC and Clang can diagnose
  missing cases with `-Werror=switch`. Handle invalid runtime values after the switch when needed. Reserve
  `default` for intentional partial matches where future members should also take the fallback.
- **Unreachable paths.** Exhausting the declared members does not exclude invalid enum values. Use
  `TH10_UNREACHABLE()` after a switch only when all cases exit and a documented invariant rules out other
  values. Keep defensive fallbacks at API boundaries. Debug builds abort; reaching the release builtin is
  undefined behavior.
- **Win32 detail stays in the result or is dropped.** When a Win32 call fails, capture `GetLastError()` immediately
  into the result *before* any other call can clobber it (see `th10_open` in `src/th10/session.c`).
- **`bool` return plus an optional out-parameter is the internal read idiom.** `th10_read_memory` reports success and
  takes an optional `th10_read_failure *`; callers that only branch pass `NULL`. Reuse it instead of calling
  `ReadProcessMemory` directly.
- **Addresses and offsets live in one place.** Game addresses are `static const uintptr_t` in `src/th10/internal.h`;
  structure offsets that are relative to a pointer the snapshot already resolved stay in the file that reads them
  (`src/th10/snapshot.c`). Every one of them keeps a comment saying what it holds and how it was verified — including the
  traps (see `TH10_SCENE_ADDRESS` and the note on `0x00474C40`).
- Use `/* ... */` comments with leading ` * ` continuation lines. Keep rationale near the code that depends on it.
- **Public headers are documented in Doxygen style.** Each game exposes one header under `include/`.
  Its comments carry markup as well as prose: `/** ... */` blocks with `@brief`, plus `@param`, `@return` and
  `@note` where they apply, and `/**< ... */` on enumeration members, struct fields and union members. The design
  rationale that was already there stays in the block body — the markup is added around it, not instead of it. There
  is deliberately no `Doxyfile`: nothing renders these comments today, they are read by people and by agents.
- **Internal code keeps the plain narrative style.** `src/`, `tools/`, `tests/` and the internal headers stay on
  `/* ... */` blocks written for the maintainer; do not sprinkle Doxygen markup there.
- **Declare variables at the top of the block** and initialize them there, as the existing functions do.
- **Do not grow the public API for a single caller.** A helper that only one module needs stays `static` there; the
  public header carries what both `th10ctl` and the Python binding use.
- **Each `_native.c` includes only its own public game header from this project.** Neither binding may include
  private headers from `src/`.
- **Release memory on every path.** The snapshot arrays are owned by the caller of `th10_snapshot_init` /
  `th10_snapshot_clear` / `th10_snapshot_destroy`; the extension keeps one snapshot object alive per session. New
  allocations in `_native.c` need matching cleanup in `tp_dealloc` and in every error branch.

### Python conventions

- Target Python 3.14. Annotate fully, including `-> None`. Do not use `from __future__ import annotations` or
  hide names used in annotations behind `TYPE_CHECKING`; annotations must resolve at runtime.
- Import dependencies at module scope. Fix missing dependencies through Pixi, not sentinel imports, conditional
  exports or skipped tests. Do not lower Python or training dependency floors without verifying wheel support.
- Value types are `@dataclass(frozen=True, slots=True)` (`python/auto_th10/types.py`). Keep them immutable.
- Keep the layer thin and declarative: Win32 behavior belongs in C, and `session.py` should stay a named wrapper over
  `_native`. Anything that drives the game (the environment, the key sequences in `restart.py`) stays in
  `python/auto_th10/`; anything that decides or records (a policy, a loop, an entry point) belongs in `training/`.
- Policies decide from `Observation` only. Use `snapshot()` and `screen()` in the step loop, not coarse `state()`.
  Raise `NotInStage` instead of injecting gameplay input into menus, unknown screens or disallowed endings.
  Only clear endings before the first episode or under `OnDeath.RESTART`; resume pauses from `Return to Game` only.
- Use `StrEnum` for text enums mirroring native constants. Export public names through `auto_th10.__all__`.
- Match local style (four spaces, PEP 8 names). Extend the existing `unittest` suites.

## Formatting

For tracked C and header changes, preview the [pinned formatter](README.md#building) from the repository root:

```powershell
pixi run git-clang-format -f --diff HEAD -- path/to/file.c
```

Omit `--diff` to apply only if the preview is confined to your edits. Otherwise adjust your lines manually.
The helper compares against `HEAD`, including previously staged and unstaged changes, and skips untracked files.
Match surrounding style for new files. Never stage files to format them or reformat whole existing files.

## Verification

### Automated checks

Use the [test guide](tests/README.md) to select focused checks. Run `pixi run test` before submitting code.
Keep automated tests independent of the game. Use `pixi run analyze` for native static analysis and
`pixi run bench-policy` to compare decision latency when changing per-frame policy work.
For documentation-only changes, check links, examples and the diff instead.

[Windows CI](.github/workflows/ci.yml) runs on pushes and pull requests to `main` and supports manual runs.
To reproduce its checks locally with Pixi 0.82.1, run from the repository root:

```powershell
pixi lock --check
pixi run --locked test-c --no-tests=error
pixi run --locked build-release
pixi run --locked ctest --test-dir build/release --output-on-failure --no-tests=error
pixi run --locked test-python
pixi run --locked analyze
```

### Live game verification

Read [docs/game-ui.md](./docs/game-ui.md) before driving the UI. Build with `pixi run build`, then use
`pixi run ctl10 snapshot` to inspect a legally obtained running game. CLI commands and input-backend details are in
[README.md — Manual Testing](./README.md#manual-testing).

`th10ctl hold` defaults to the background-input bridge, which `Th10Env` also enables. The bridge verifies the
executable hash and patch-site bytes; incompatible builds are refused without automatic foreground fallback. The
explicit foreground path uses `th10_focus` for keyboard focus and IME handling.

### Training and evaluation

Training and evaluation require a running game with a stage entered by hand. Entry points, smoke-run commands,
checkpoint/resume details, and evaluation limits are in
[training/README.md — Running the agent](./training/README.md#running-the-agent).

DAgger/PPO updates and checkpoint staging run while paused; checkpoints are published only after verifying the resume
boundary. A failed update leaves the game paused and releases held input.

## Independent read-only review

After implementing and testing substantive code changes, request an independent subagent review when available. This
covers behavior, memory addresses/offsets, public C APIs, the CPython binding, input injection, and non-trivial
refactoring. Documentation-only, comment-only, and obviously mechanical changes are exempt.

The reviewing subagent must:

- Stay read-only: no file edits or git writes.
- Read the request, applicable instructions, and exact changes; do not attribute unrelated user edits to the primary
  agent.
- Independently check correctness, regressions, edge cases, and test gaps. Pay particular attention to struct offsets
  and strides, pointer lifetimes across `th10_snapshot_clear`/`th10_snapshot_destroy`, handle leaks across
  `th10_open`/`th10_close`, and C error propagation into Python exceptions.
- Report actionable findings with severity, location, reasoning, and a triggering example where practical. If none,
  say so and summarize the areas examined.

Validate findings, fix confirmed issues, rerun affected tests and recheck formatting. Repeat review only for
high-severity fixes or material design changes. Review does not replace tests. The primary agent remains responsible
for the final result, including delegated work.

## Submission

Leave changes in the working tree unless explicitly authorized to write to Git. Check `git diff --check` and,
when committing, inspect the exact staged diff and run `git diff --cached --check`. Report what changed, which
checks ran, what remains unverified and any unexpected staged changes.

### Commit messages

Follow [the template](.gitmessage): `<type>(<scope>): <subject>`. Use a type such as `feat`, `fix`, `refactor`,
`docs` or `chore` and the affected area (e.g. `core`, `input`, `python`, `training` or `workflow`). Split independent
changes into separate commits. Explain the rationale and verification in the body where useful.
Include the template's `Assisted-by` trailer for model-produced material; omit it for entirely human-written work.
