# AGENTS.md — Developer Guide for `auto-th10`

Workflow, tooling, tests, and coding conventions for AI agents. Human-facing documentation is in
[README.md](./README.md); agent-layer design notes are in [training/README.md](./training/README.md).

## Mandatory rules

- **Git writes require explicit human instruction.** Do not stage, commit, push, open PRs/issues, or perform other
  repository/remote write operations without it.
- **The git index is human-owned shared state.** Leave unexpected staged changes untouched; mention them in the final
  report without treating their presence alone as a blocker.
- **After code changes, run the affected build and tests** (see [Build and test](#build-and-test)). Do not declare a
  change verified on inspection alone.
- **Keep changes focused.** Touch only what the request needs; do not reformat or reorganize unrelated code
  (see [Formatting](#formatting)).
- **Stop and report misguided requests.** For false premises, wrong directions, or incorrect changes, give concrete
  evidence (paths, code, tests) and propose a correction. Do not silently comply or reinterpret the request. If only
  the approach is unclear, proceed or ask a focused question.
- **Never invent memory addresses or offsets.** Every address in `src/internal.h` and every offset in `src/snapshot.c`
  was verified against a running `th10.exe` 1.00a. New ones have to be verified the same way and their comment has to
  say how, or how they were found (see [C conventions](#c-conventions)).

## Project layout

Windows-only project: a C core that reads and drives a running Touhou 10 (Mountain of Faith) process through Win32, a
CPython extension over it, and an agent/training layer in Python.

| Path | Purpose |
|------|---------|
| `include/auto_th10/auto_th10.h` | The public C API — the only header a consumer includes |
| `src/` | Win32 implementation; `internal.h` holds the session struct and the verified game addresses |
| `python/auto_th10/_native.c` | CPython extension module (`_native`) — the only file that touches the CPython API |
| `python/auto_th10/` | Python layer: `session.py`, `types.py`, `env.py` (observations and the episode lifecycle), `restart.py` (the key sequences out of a menu), re-exported by `__init__.py` |
| `tools/th10ctl.c` | `th10ctl`, the command line driver over the same C API — see [README.md](./README.md#manual-testing) |
| `docs/game-ui.md` | The game's menus and endings, screen by screen — read it before driving the UI |
| `tests/c/test_c_api.c` | C test (ctest target `c_api`) |
| `tests/python/` | `unittest` suites, with the shared fakes in `fakes.py` |
| `training/` | Scripted policies, data collection, DAgger/PPO training, and model evaluation — see [training/README.md](./training/README.md) |
| `CMakeLists.txt`, `CMakePresets.json` | Build description and `dev`/`release` presets |
| `pixi.toml` | Toolchain and task definitions |

The game executable, its data files, saves, and localization patches are not part of this repository and must not be
added to it (`README.md`). Tests never need the game to be running; only manual verification does.

## Development environment

The toolchain comes from [Pixi](https://pixi.sh/) — do not install a compiler, CMake, or Python separately:

- MinGW-w64 GCC (`gcc_win-64`)
- CMake and Ninja
- Python 3.14 with `scikit-build-core`

`CMakeLists.txt` fails on any non-Windows host, and no other platform is supported. `clang-format` is not part of the
Pixi environment either; see [Formatting](#formatting) for the optional formatting step.

## Workflow

1. **Locate** – Read [README.md](./README.md) for the layout, [training/README.md](./training/README.md) for the agent
   layer, and `src/internal.h` when the change involves a memory address. Know which layer the change belongs to: Win32
   work goes in `src/`, brand-new C behavior is exposed through `include/auto_th10/auto_th10.h`, and anything that is
   just plumbing belongs in `python/auto_th10/`.
2. **Code** – Follow [Coding conventions](#coding-conventions) below, and match the style of the file you edit.
3. **Test** – Run the affected checks in [Build and test](#build-and-test); build debug command-line tools before using
   them.
4. **Review** – For substantive code changes, follow [Independent read-only review](#independent-read-only-review).
5. **Report** – Follow the git-write restriction above; leave changes in the working tree and report what changed and
   how it was verified.

## Commit messages

Commits follow the shape `<type>(<scope>): <subject>`, with a body explaining *why* the change is needed, and optional
trailers. The reference template is [`.gitmessage`](./.gitmessage).

Used in this repository:

- Types: `feat`, `fix`, `refactor`, `chore`. Add others only when they clearly fit better.
- Scopes: the area touched — `state`, `snapshot`, `memory`, `input`, `capture`, `cli`, `python`.
- Trailers: `Assisted-by: <model name> [<version>]` when material was produced by a model, `Closes #123` for issues.

Explain the problem, rationale, and verification in the commit body; discuss alternatives or tradeoffs when relevant.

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

The primary agent must validate findings, fix confirmed issues, and rerun affected checks. One review pass normally
suffices; repeat only for high-severity fixes or material design changes. Review does not replace automated checks.
The primary agent remains responsible for the final result, including delegated work.

## Quick commands (run from repository root)

### Build and test

```powershell
pixi run build            # configure (--fresh) + debug build into build/dev
pixi run test-c           # build, then ctest --preset dev
pixi run test-python      # all Python tests, including RL/Gym; rebuilds extension on import
pixi run test-training    # test_rl_*.py subset for focused RL/Gym iteration
pixi run test             # test-c, test-python, and test-training
```

Use `test-c` for C changes, `test-python` for Python changes, and `test-training` for focused RL/Gym checks.
`test-c` includes the debug build; no separate `build` is needed. `test` runs all configured tasks, so its RL/Gym tests
currently run through both `test-python` and `test-training`.

Release build on its own:

```powershell
pixi run build-release    # configure-release + release build into build/release
```

Notes:

- Pixi installs the project as an editable PyPI path dependency. Python source changes are visible immediately;
  scikit-build-core keeps a persistent build directory and rebuilds the release extension on import after C changes.
  `pixi run build` still produces the separate debug binaries used by `th10ctl` and the C tests.
- `pixi run ctl ...` runs `build/dev/th10ctl.exe`, so run `pixi run build` first.
- The CMake options are `-DAUTO_TH10_BUILD_PYTHON`, `-DAUTO_TH10_BUILD_TESTS`, `-DAUTO_TH10_BUILD_TOOLS` (all `ON` by
  default). The Pixi tasks always use the full set, so for a narrower build run the CMake steps yourself:

  ```powershell
  cmake --preset dev --fresh -DAUTO_TH10_BUILD_PYTHON=OFF
  cmake --build --preset dev
  ctest --preset dev
  ```

### Formatting

Formatting is **not** a required step: match the style of the file you are editing and leave the rest of it alone.
`.clang-format` at the repository root is the style definition; its `PointerAlignment` is `Right`, matching the
`th10_session *session` form used throughout the tree.

If you do want clang-format, run it through the `git-clang-format` script, which formats only the lines that differ
from a commit (default `HEAD`) and leaves the rest of each file untouched:

```powershell
git-clang-format -f             # rewrite the lines that differ from HEAD
git-clang-format -f --diff      # print that change instead of writing it
```

- Never run `clang-format` over a whole file or over the tree. The sources still differ from what the configuration
  asks for in other ways — `SeparateDefinitionBlocks`, `IndentCaseLabels: false`, hand-wrapped parameter lists and
  aligned trailing comments — so a whole-file run is hundreds of lines of unrelated churn.
- Without `-f`/`--force` the script refuses a file with unstaged changes ("Please commit, stage, or stash them
  first"): it is built to format what is already staged. Staging is a repository write an agent must not perform on
  its own (see [Mandatory rules](#mandatory-rules)), so pass `-f`.
- It skips untracked files (a brand-new file has no diff to format) and extensions outside clang-format's default
  list, and exits `1` when it changed a file and `0` when it did not.
- If `git clang-format` prints nothing and exits `49` on this machine, call `git-clang-format` directly: an
  extension-less copy of the script shadows the `.bat` wrapper on `PATH` and git cannot execute it.

### Manual testing against a running game

Read [docs/game-ui.md](./docs/game-ui.md) before driving the UI. Build with `pixi run build`, then use
`pixi run ctl snapshot` to inspect a legally obtained running game. CLI commands and input-backend details are in
[README.md — Manual Testing](./README.md#manual-testing).

`th10ctl hold` defaults to the background-input bridge, which `Th10Env` also enables. The bridge verifies the
executable hash and patch-site bytes; incompatible builds are refused without automatic foreground fallback. The
explicit foreground path uses `th10_focus` for keyboard focus and IME handling.

### Training and model evaluation

Training and evaluation require a running game with a stage entered by hand. Entry points, smoke-run commands,
checkpoint/resume details, and evaluation limits are in
[training/README.md — Running the agent](./training/README.md#running-the-agent).

DAgger/PPO updates and checkpoint staging run while paused; checkpoints are published only after verifying the resume
boundary. A failed update leaves the game paused and releases held input.

## Coding conventions

General:

- Follow the existing style and structure of the module you touch.
- Keep related declarations, helpers, fixtures, and assertions together; reorder only for dependencies or clearer
  structure.
- **Deduplicate shared knowledge, not matching text.** Extract only when a clear name and contract justify coupling
  the call sites. Keep copies if the abstraction needs extra flags or parameters just to accommodate them; reconsider
  at a third instance or when all copies need the same change.
- Preserve current behavior unless the change intentionally updates it.
- Add or update tests when behavior changes. Extend the existing suites rather than adding a new framework.

### Lifetimes

A resource has one owner, which constructs and releases it.

- **Owners construct their resources.** An owner builds its session, process handle, or stage clock and releases it
  through `th10_close`, `Th10Env.close`, or `tp_dealloc`. Do not inject prebuilt owned resources or add `_owns_session`
  flags. Tests patch the constructor the owner calls; see `make_environment()` in `tests/python/fakes.py`.
- **Ownership transfer invalidates the old holder.** In C, assign the pointer to the new holder and set the old one to
  `NULL` at the transfer site. Callers track their own pointer state, as `th10ctl` does with `g_session`.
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

C17 throughout (`c_std_17` in `CMakeLists.txt`). `th10_core` and `th10ctl` are compiled with `-Wall -Wextra -Wpedantic`
(MinGW-w64) or `/W4 /utf-8` (MSVC); the extension module adds `/U_DEBUG` and the release CRT on MSVC. Keep the build
warning-free.

- **Public API naming and shape** – public symbols carry the `th10_` prefix, types are `th10_something`, enum members
  are `TH10_SOMETHING`, internal helpers are `static` and unprefixed. `include/auto_th10/auto_th10.h` is a C header
  that is also consumed by C++: keep the `extern "C"` guard and include guards (`AUTO_TH10_..._H`).
- **Errors travel in tagged results, not in globals.** A fallible entry point returns a `th10_*_result` struct with a
  `tag` enum and a `value` union carrying the details (see `th10_open_result`, `th10_input_result`,
  `th10_snapshot_result`). Add a new tag member instead of overloading an existing one, and put input validation
  failures in the tag list too (`TH10_*_INVALID_ARGUMENT`, `TH10_*_INVALID_SESSION`).
- **Win32 detail stays in the result or is dropped.** When a Win32 call fails, capture `GetLastError()` immediately
  into the result *before* any other call can clobber it (see `th10_open` in `src/session.c`).
- **`bool` return plus an optional out-parameter is the internal read idiom.** `th10_read_memory` reports success and
  takes an optional `th10_read_failure *`; callers that only branch pass `NULL`. Reuse it instead of calling
  `ReadProcessMemory` directly.
- **Addresses and offsets live in one place.** Game addresses are `static const uintptr_t` in `src/internal.h`;
  structure offsets that are relative to a pointer the snapshot already resolved stay in the file that reads them
  (`src/snapshot.c`). Every one of them keeps a comment saying what it holds and how it was verified — including the
  traps (see `TH10_SCENE_ADDRESS` and the note on `0x00474C40`).
- **Comments explain why, not what.** Use `/* ... */` blocks, wrap at the file's column limit, and continue with a
  leading ` * `. Long explanations of a decision belong on the declaration or next to the code that depends on it.
- **The public header is documented in Doxygen style.** `include/auto_th10/auto_th10.h` is the only header a consumer
  sees, so its comments carry markup as well as prose: `/** ... */` blocks with `@brief`, plus `@param`, `@return` and
  `@note` where they apply, and `/**< ... */` on enumeration members, struct fields and union members. The design
  rationale that was already there stays in the block body — the markup is added around it, not instead of it. There
  is deliberately no `Doxyfile`: nothing renders these comments today, they are read by people and by agents.
- **Internal code keeps the plain narrative style.** `src/`, `tools/`, `tests/` and the internal headers stay on
  `/* ... */` blocks written for the maintainer; do not sprinkle Doxygen markup there.
- **Declare variables at the top of the block** and initialize them there, as the existing functions do.
- **Do not grow the public API for a single caller.** A helper that only one module needs stays `static` there; the
  public header carries what both `th10ctl` and the Python binding use.
- **Of project headers, `python/auto_th10/_native.c` includes only `auto_th10/auto_th10.h`.** The binding consumes the
  public API and must not include `src/internal.h`.
- **Release memory on every path.** The snapshot arrays are owned by the caller of `th10_snapshot_init` /
  `th10_snapshot_clear` / `th10_snapshot_destroy`; the extension keeps one snapshot object alive per session. New
  allocations in `_native.c` need matching cleanup in `tp_dealloc` and in every error branch.

### Python conventions

The Python floor is 3.14 (`pyproject.toml`), which is also what Pixi installs (`pixi.toml`), so the whole standard
library is available — `StrEnum`, `typing.Self` and `except*` included, no shim needed. Nothing runs the suite on an
older interpreter, so a lower floor would be an unverified claim rather than a supported one.

The floor reaches the `train` extra as well: `torch>=2.9` and `numpy>=2.3.2` are the first releases shipping `cp314`
wheels, so lowering either pin would advertise an install that cannot resolve.

- Annotate fully, including `-> None` return types. Do not add `from __future__ import annotations`: 3.14 evaluates
  annotations lazily (PEP 649), which is what a forward reference needs, and it leaves them real objects instead of
  strings. The price is that a reader may evaluate any annotation, so every name an annotation names has to exist at
  runtime — do not import a name in an `if TYPE_CHECKING:` block just to annotate with it.
- **A missing dependency raises; the fix is Pixi.** Import what a module needs at the top of that module: no
  `try`/`except ModuleNotFoundError` with a sentinel `None`, no `skipIf`, and no `__init__` that leaves a module
  unexported to stay importable without it. A guard turns "this environment is broken" into "that optional part is not
  installed" and hides the real failure behind a skip. `training/` is not in the wheel either (`wheel.packages` ships
  `python/auto_th10` only), so there is no base installation to protect.
- Value types are `@dataclass(frozen=True, slots=True)` (`python/auto_th10/types.py`). Keep them immutable.
- Keep the layer thin and declarative: Win32 behavior belongs in C, and `session.py` should stay a named wrapper over
  `_native`. Anything that drives the game (the environment, the key sequences in `restart.py`) stays in
  `python/auto_th10/`; anything that decides or records (a policy, a loop, an entry point) belongs in `training/`.
- Keep the agent on a short leash, because every mistake here ends the same way — an agent typing into a menu. A policy
  decides from an `Observation` and nothing else; the step loop never calls the coarse `state()` (it answers playing
  against paused from the pause menu's own page, and says less than `snapshot()` and `screen()` do between them); and
  `Th10Env` raises `NotInStage` rather than inject a key for a menu, an unknown screen, or an ending it
  is not allowed to leave. The two things it does clear are both in the way of a run: an ending on screen — before the
  first episode, or left there by the previous one under `OnDeath.RESTART` — and a pause menu the game was left on,
  which `reset()` leaves from `Return to Game` only — no run can start behind it.
- Text-producing enums that mirror C constants derive from `StrEnum`, so a member compares equal to the raw name the C
  side returns *and* prints as that name (`Scene` and `ScreenKind` in `session.py`).
- Export public names explicitly through `__all__` in `python/auto_th10/__init__.py`.
- Use `unittest`, not a third-party test framework: suites live in `tests/python/test_*.py` and are run with
  `python -m unittest discover -s tests/python` (which is what `pixi run test-python` does).
- There is no configured Python formatter or linter (no ruff/black/mypy configuration). Match the surrounding modules:
  4 spaces, PEP 8 names, module and function docstrings that state the reason for the design rather than restating the
  code.

### Tests

- `tests/c/test_c_api.c` exercises the API's contract without the game: invalid-argument and invalid-session paths,
  and the snapshot array lifecycle (`init` → `clear` keeps storage → `destroy` releases it). Extend it in the same
  style; it must keep passing with no game running.
- `tests/python/` covers the Python layer's own logic (enum values, native-dictionary conversion) and likewise needs no
  game. Do not write tests that attach to the game — verify those by hand with `th10ctl` and say so in the change
  report.
