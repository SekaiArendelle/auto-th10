# auto-th10

[![CI](https://github.com/SekaiArendelle/auto-th10/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SekaiArendelle/auto-th10/actions/workflows/ci.yml)

Win32 observation and control for TH10 (東方風神録), experimental TH11 (東方地霊殿),
and experimental TH15 (東方紺珠伝).
Each game has an independent C17 library and CPython extension. The Python adapters
project native frames into the shared `auto_th.Observation` used by scripted policies.

## Directory Structure

```text
include/auto_th10/  Public TH10 C API (th10_core)
include/auto_th11/  Public TH11 C API (th11_core)
include/auto_th15/  Experimental TH15 C API (th15_core)
src/th10/           TH10 process, memory, state and input
src/th11/           TH11 process, memory, state and input
src/th15/           TH15 stage sampling and Win32 input
src/common/         Private storage and verified window helpers, not a cross-game API
python/auto_th10/   TH10 binding and environment
python/auto_th11/   TH11 binding, native records, projection and environment
python/auto_th15/   TH15 binding, projection and background environment
python/auto_th/     Shared policy types and environment protocol
training/           Data collection, training, and evaluation entry points
tests/              C and Python tests
```

C clients include [auto_th10.h](include/auto_th10/auto_th10.h),
[auto_th11.h](include/auto_th11/auto_th11.h) or [auto_th15.h](include/auto_th15/auto_th15.h)
and link only the matching target. No C library requires Python. See [C-only builds](tests/README.md) and
[scripted play](training/README.md#running-the-agent).

## Building

Requires Windows and [Pixi](https://pixi.sh/). Pixi provides the compiler,
CMake, Ninja, and Python; the default toolchain is MinGW-w64 GCC.

Run all automated tests (includes the debug build):

```powershell
pixi run test
```

See [Testing](tests/README.md) for focused tests, static analysis, benchmarks,
and live verification. Pixi also supplies the pinned formatter; preview changes
with `pixi run git-clang-format -f --diff HEAD -- path/to/file.c`. Omit
`--diff` to apply only after reviewing the affected lines.

To build only the debug binaries:

```powershell
pixi run build
```

Pixi installs the Python package as an editable PyPI path dependency. Python
source changes are visible immediately, while importing the package rebuilds
the native extension when its C sources changed. To produce the standalone
release build separately:

```powershell
pixi run build-release
```

## Manual Testing

Build the drivers with `pixi run build`. For TH15 (windowed 1.00b, Pointdevice Easy-Lunatic; live verification on Easy only):

```powershell
pixi run ctl15 state
pixi run ctl15 snapshot
pixi run ctl15 hold --background 25 right focus shoot
```

The first two commands are read-only. For the last, pause on **Return to Game**.
With `--background` the game may be unfocused but must not be minimized. This
uses the verified 1.00b game's own Win32 keyboard polling path and an attached
thread queue, not desktop scan codes. It temporarily clears the DirectInput
selector in the running process and restores it on orderly cleanup, without
changing the executable or config. Do not force-kill the controller while it is
active: cleanup cannot run. If cleanup fails with TH15 still running, close and
reopen the game before attempting another background hold. Omit the option to
use foreground scan codes instead;
focus loss in that mode stops input and can prevent re-pausing. The driver resumes
with Z, holds for 1–600 stage frames and requests pause with Escape. Timing can
overshoot; the driver does not handle chapter retries.
The CLI snapshot uses `th15_read_snapshot_with_items`; `th15_read_snapshot` skips
the large item pool for frame loops. Snapshots report raw resources (lives are disabled in Pointdevice), player, aim
targets, enemy contact candidates, enemy bullets, laser hit rectangles and active drops.
TH15 1.00b selects circular or axis-aligned bullet hitboxes by flags, independently
of sprite, with optional scaling. Of the four laser classes, line and infinite
lasers contribute rectangles and curves contribute segments. Beam has no damaging
callback. Geometry excludes warning-only or inactive objects and player hit extents.
For moving lines the TH15 adapter supplies extension rate and limit. It pairs
live slots by age progression, not by angle or script ID (both can repeat).
The policy combines native post-extension translation with origin drift inferred
from successive observations, including across the extension limit. It cannot
foresee a scripted reversal or infer the extra drift on a line's first sample.
If a concurrent update invalidates a read, the backend retries the whole snapshot
up to twice. Persistent invalid links or unknown active laser types remain errors;
the policy never receives a truncated list as a fallback.
Circular contact dimensions are available; oriented-box rotation and custom contact
geometry are not resolved. The bullet-side
hit-test flag distinguishes protected spawning bullets from those that can test for
a hit; it does not account for player immunity. For Python scripted play with the
same background backend, see [Running the agent](training/README.md#running-the-agent).

For TH11 (windowed 1.00a, keyboard polling),
use `pixi run ctl11` to run `build/dev/th11ctl.exe`:

```powershell
pixi run ctl11 state                     # scene, stage, clock and menu cursor
pixi run ctl11 snapshot                  # one stable frame in native units
pixi run ctl11 hold 10 left focus shoot  # 10 decision steps, not milliseconds
```

Start TH11 `hold` paused on **Return to Game**, with the window unminimized.
It resumes, holds for 1–600 steps, then pauses again if still playing in the
same stage. It stops on a stage change rather than carrying input across loading.
For the Python environment's cross-stage behavior use `pixi run python -m auto_th11 hold 10 left focus shoot`.

`th10ctl` is a small command line driver that talks to a running game through
the same C API, without going through the Python extension. It is built by
default (`-DAUTO_TH10_BUILD_TOOLS=OFF` skips it). Run `pixi run build` first;
`pixi run ctl10 ...` is a shortcut for `build/dev/th10ctl.exe ...`.

Read [docs/game-ui.md](./docs/game-ui.md) before driving menus or endings.
One-shot commands attach, act, and detach:

```powershell
.\build\dev\th10ctl.exe snapshot              # attach, print one snapshot, detach
.\build\dev\th10ctl.exe -j snapshot           # the same snapshot as JSON on stdout
.\build\dev\th10ctl.exe -v snapshot           # list every enemy, bullet, laser and pickup
.\build\dev\th10ctl.exe state                 # menu / playing / paused / game over
.\build\dev\th10ctl.exe screen                # screen kind and cursor
.\build\dev\th10ctl.exe screen 90             # highlight 終 in name entry; no key press
.\build\dev\th10ctl.exe frames                # stage frame counter; freezes while paused
.\build\dev\th10ctl.exe shot shot.bmp         # capture the game window into a BMP file
.\build\dev\th10ctl.exe hold "shoot focus" 500  # press for 500 ms, then release
.\build\dev\th10ctl.exe windows               # list candidate windows when attach fails
.\build\dev\th10ctl.exe launch <path to>\th10.exe
```

`shot` goes through `PrintWindow`, so it reads the game window itself instead of
the screen: it works while the game is in the background or covered over, and
needs neither the focus nor the foreground. The output is an uncompressed
32-bit BMP (about 1.2 MB at 640x480), because that is what the Win32 blit path
produces and the binding carries no image encoder.

`hold` runs the press, the wait, and the release inside a single process. A
DirectInput game polls its input every frame, so keystrokes whose duration
depends on how quickly the next command arrives are not reliable.

Holding an action down is therefore one command:

```powershell
.\build\dev\th10ctl.exe hold "shoot focus" 500   # press both for 500 ms, then release
.\build\dev\th10ctl.exe --input-backend foreground hold left 300  # compatibility path
.\build\dev\th10ctl.exe watch 100 20            # 20 snapshots, 100 ms apart
```

`hold` selects the background-input bridge by default. It does not foreground the game
or send keys to the desktop: the bridge replaces the action word after the game
has combined DirectInput and joystick state, before the original held/pressed/
released and movement logic runs. Each update carries a 120-frame lease, so a
controller that disappears falls back to physical input in about two seconds;
normal close restores the original instructions immediately. Installation first
checks the executable's exact SHA-256 and then the patch-site instructions in
the running process. The verified set is the original `th10.exe` 1.00a plus the
`th10chs.exe` and `th10cht.exe` builds listed below; another build is refused
instead of guessed from its filename or eight matching bytes.

The optional `--input-backend foreground` compatibility path gives the game
focus and sends virtual keys to the desktop. `th10_focus` handles keyboard focus
and suppresses IME handling that can swallow `Z`/`X` on this path. Foreground
input can interfere with other keyboard use and is never selected as an
automatic fallback when the background bridge rejects an executable.

Verified background-input executables:

| Executable | SHA-256 |
|------------|---------|
| `th10.exe` 1.00a | `2F14760B6FBBF57549541583283BADB9A19A4222B90F0A146D5AA17F01DC9040` |
| `th10chs.exe` | `97FDCEDE942D425BBB21A08067D95E08D916874A1CB399D73BE16737AFCA6A17` |
| `th10cht.exe` | `3B2BDA90816BF4E5168A1A0AE0B33902D5C9BEE980B9DCA735848BE098646610` |

The two localized builds have the same PE layout and input-reducer bytes as the
original; their code changes are confined to font creation arguments. Other
localized builds can still attach, read snapshots and use explicit foreground
input, but `background_input=True`, training and the default `th10ctl hold` reject
them until their exact binary has been verified.

No command ever waits for input, so the tool is safe to call from a script:
without a command it prints its usage, and `watch` reads 10 snapshots by default
and only runs until interrupted when given an explicit `0`.

Errors go to stderr and results to stdout, so `-j` output can be piped into
other tools.

Snapshot resources are `th10_resource` entries in C and `Resource` objects in
Python. CLI JSON uses `[x, y, kind]` instead of coordinate pairs. The numeric ID
is the game's pickup effect (see `th10_resource_kind`), not a sprite index.
Python exposes `item.kind` as a `ResourceKind`, `item.is_power` for both sizes and
variants, and `item.raw_kind` even when the ID maps to `ResourceKind.UNKNOWN`.
Rebuild native consumers: the resource array element size has changed.

## Training and Evaluation

See [training/README.md — Running the agent](./training/README.md#running-the-agent)
for entry points, a short smoke run, TensorBoard, checkpoints, and resuming training.
These commands require a verified game executable already running in a stage entered by hand.

## Game Files

The game executable, data files, saves, and localization patches are not part of this repository and should not be committed to Git. Users must legally obtain the game and launch it before calling `Session`. For downloading Touhou series games (e.g., TH10), you can visit https://cloud.lilywhite.cc/.

The current memory layout uses the TH10 reverse-engineering results from the original project.

## Python Example

```python
from auto_th10 import Action, Session

with Session(background_input=True) as game:
    game.set_input(Action.SHOOT | Action.FOCUS)
    snapshot = game.snapshot()
    print(snapshot.player, len(snapshot.enemy_bullets))
```

Thanks to [TH10AI](https://github.com/Infinideastudio/TH10AI) for the reverse-engineering research.
