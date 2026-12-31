# Testing auto-th10

Run these tasks from the repository root on Windows with [Pixi](https://pixi.sh/).
Automated tests and benchmarks do not open a game session.

| Task | Scope |
| --- | --- |
| `pixi run test-c` | Fresh debug configuration, build, then CTest (C API, CLI backend selection, native mapping) |
| `pixi run test-python` | `unittest` discovery in `tests/python/`, including training and Gym |
| `pixi run test-training` | Only `test_rl_*.py`; use `test-python` for scripted policies and the episode loop |
| `pixi run test` | CTest and all Python tests, once each |
| `pixi run analyze` | Separate MinGW GCC debug build with `-fanalyzer -Werror` in `build/analysis` |
| `pixi run bench-policy` | [Synthetic decision latency](../training/README.md#measuring-decision-latency), not a pass/fail test |

Run one Python module while iterating, for example:

```powershell
pixi run python -m unittest discover -s tests/python -p test_policy.py -v
```

## Build configurations

`pixi run build` configures `build/dev` with `--fresh` and builds the debug targets.
`--fresh` resets CMake's cache; it does not delete the entire build tree.
`pixi run build-release` builds the separate `build/release` tree.
The editable Python package uses its own persistent scikit-build-core directory:
imports rebuild the release extension after C changes, not the debug CLI.

The `dev` preset enables `AUTO_TH10_BUILD_PYTHON`, `AUTO_TH10_BUILD_TOOLS` and
`AUTO_TH10_BUILD_TESTS` by default. To isolate both C libraries without the bindings
or CLI, use a separate directory so the reduced configuration cannot affect `ctl10`:

```powershell
pixi run cmake --preset dev -B build/core-only --fresh -DAUTO_TH10_BUILD_PYTHON=OFF -DAUTO_TH10_BUILD_TOOLS=OFF
pixi run cmake --build build/core-only
pixi run ctest --test-dir build/core-only --output-on-failure
```

## C test organization

CTest runs one executable per game/module; the lightweight
[`c/support/test.h`](c/support/test.h) runner reports named cases inside each executable.
Tests are grouped by game in `c/th10/`, `c/th11/` and `c/th15/`:

- `test_api.c`: public headers and the real core library; invalid arguments, result tags and lifetimes.
- `test_snapshot.c` / `test_resources.c`: synthetic memory scenes and storage reuse.
- `test_input.c` / `test_keyboard.c`: fake-backed input failures, cleanup and key mapping.
- `test_mapping.c`: included CPython binding, with interpreter setup/teardown.
- `test_cli.c`: fake-backed CLI behavior; TH10 uses `cli_session.cmake` to check subprocess output.

Public API tests link the core library. White-box `internal` tests may include the implementation
and replace its dependencies, but must not also link another copy of that implementation.
Do not enlarge the public API just to expose an internal function to tests.

Each case is a `static void test_behavior(test_context *test)` function. Register it explicitly:

```c
#include "test.h"

static void test_example(test_context *test) {
    CHECK(2 + 2 == 4);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_example);
    return test_result(&context);
}
```

`CHECK` records a failure and continues; `REQUIRE` records a failure and returns from the
current function. Both evaluate the expression once and remain enabled in Release builds.
Use `REQUIRE` before dereferencing results whose existence is not guaranteed. It is not an
exception or an automatic teardown mechanism: keep owned-resource cleanup in an outer fixture
wrapper when a checking helper can return early. Run each independent case with a fresh fixture;
retain sequences when testing transitions such as `clear`/reuse or failure/recovery.

CTest names follow `th11_snapshot`, etc. Labels select games or dependency boundaries:

```powershell
pixi run ctest --test-dir build/dev -L th11 --output-on-failure
pixi run ctest --test-dir build/dev -L binding --output-on-failure
pixi run ctest --test-dir build/dev -R snapshot --output-on-failure
```

Available labels are `th10`, `th11`, `th15`, `core`, `internal`, `binding`, `cli` and `support`.
The support test exercises failure reporting, continuing after failure and `REQUIRE` under
`NDEBUG`; its deliberately failing nested run is expected and does not fail the outer test.
CTest filters select executables, not individual cases.

## Adding tests

- Extend the relevant game's module test rather than creating a new executable per assertion.
  Check both retained storage after `clear` and released storage after `destroy`.
- Keep fixture helpers local until they represent genuinely shared behavior. Shared runner code
  belongs in `c/support/`; per-game target registration belongs in that game's `CMakeLists.txt`.
- Check C-to-Python tuple shapes and exception mapping in the game's `test_mapping.c` separately
  from native scene parsing.
- Add `unittest` cases in `tests/python/test_*.py`. Reuse [fakes.py](python/fakes.py) for snapshots and sessions;
  patch the constructor the owner calls instead of injecting an already-owned session.
- Keep performance comparisons separate from correctness assertions. Use synthetic scenes, not recorded runs.

## Live verification

Automated checks cannot establish game addresses, real input behavior or menu transitions.
For those, read [the UI guide](../docs/game-ui.md), build the debug tools, then follow
[manual testing](../README.md#manual-testing) against a legally obtained running game.
Record the version, starting screen and observed result separately from test results.
For training and evaluation, [enter a stage by hand](../training/README.md#running-the-agent).
