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

## Adding tests

- Extend [test_c_api.c](c/test_c_api.c) for public result tags, invalid arguments and session or snapshot lifetimes.
  Check both retained storage after `clear` and released storage after `destroy`.
- [test_th11_api.c](c/test_th11_api.c) links only the public TH11 library. Exercise synthetic
  scene reads and snapshot reuse in [test_th11_snapshot.c](c/test_th11_snapshot.c), without CPython.
  [test_th11_input.c](c/test_th11_input.c) simulates failed attachment cleanup and lease retention.
  Check tuple shapes and exception mapping separately in [test_th11_mapping.c](c/test_th11_mapping.c).
- Use [test_native_mapping.c](c/test_native_mapping.c) for C-to-Python result mapping.
- Add `unittest` cases in `tests/python/test_*.py`. Reuse [fakes.py](python/fakes.py) for snapshots and sessions;
  patch the constructor the owner calls instead of injecting an already-owned session.
- Keep performance comparisons separate from correctness assertions. Use synthetic scenes, not recorded runs.

## Live verification

Automated checks cannot establish game addresses, real input behavior or menu transitions.
For those, read [the UI guide](../docs/game-ui.md), build the debug tools, then follow
[manual testing](../README.md#manual-testing) against a legally obtained running game.
Record the version, starting screen and observed result separately from test results.
For training and evaluation, [enter a stage by hand](../training/README.md#running-the-agent).
