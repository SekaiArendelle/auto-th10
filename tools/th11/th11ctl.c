/* One-shot TH11 diagnostics over the public API. Unlike TH10, hold counts
 * decision steps from a verified pause, not milliseconds. */
#include "auto_th11/auto_th11.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The console callback cannot detach another thread's keyboard queue. Signal
 * the main thread instead, for the lifetime of this one-shot command. */
static volatile LONG interrupted;

static BOOL WINAPI interrupt(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT && event != CTRL_CLOSE_EVENT)
        return FALSE;
    InterlockedExchange(&interrupted, 1);
    /* Returning from CTRL_CLOSE_EVENT terminates the process. Give main a
     * bounded chance to release, pause and detach before Windows does so. */
    if (event == CTRL_CLOSE_EVENT)
        Sleep(3000);
    return TRUE;
}

static bool cancelled(void) {
    return InterlockedCompareExchange(&interrupted, 0, 0) != 0;
}

static bool fail(const char *message) {
    fprintf(stderr, "th11ctl: %s\n", message);
    return false;
}

static bool success(th11_result result) {
    switch (result.tag) {
    case TH11_OK:
        return true;
    case TH11_INVALID_ARGUMENT:
        return fail("Invalid argument");
    case TH11_INVALID_SESSION:
        return fail("Invalid session");
    case TH11_NO_MEMORY:
        return fail("Out of memory");
    case TH11_NOT_FOUND:
        return fail("No accessible supported th11.exe window");
    case TH11_WIN32_ERROR:
        fprintf(stderr, "th11ctl: Win32 error %lu\n", (unsigned long)result.value.win32_error);
        return false;
    case TH11_NOT_LOADED:
        return fail("Stage not loaded");
    case TH11_INVALID_DATA:
    case TH11_INPUT_UNAVAILABLE:
        return fail(result.value.message);
    case TH11_UNSUPPORTED_LASER:
        fprintf(stderr, "th11ctl: Unsupported laser type 0x%x\n", (unsigned)result.value.laser_type);
        return false;
    case TH11_DETACH_FAILED:
        return fail("Failed to detach keyboard");
    }
    return fail("Unknown TH11 error");
}

static bool parse_hold(int argc, char **argv, int *steps, unsigned *mask) {
    const struct {
        const char *name;
        unsigned bit;
    } keys[] = {{"left", TH11_LEFT},   {"right", TH11_RIGHT}, {"up", TH11_UP},    {"down", TH11_DOWN},
                {"shoot", TH11_SHOOT}, {"focus", TH11_FOCUS}, {"bomb", TH11_BOMB}};

    char *end;
    long count;
    if (argc < 2)
        return false;
    count = strtol(argv[0], &end, 10);
    if (*end || count < 1 || count > 600)
        return false;
    *steps = (int)count;
    *mask = 0;
    for (int i = 1; i < argc; ++i) {
        size_t j = 0;
        while (j < ARRAYSIZE(keys) && strcmp(argv[i], keys[j].name) != 0)
            ++j;
        if (j == ARRAYSIZE(keys))
            return false;
        *mask |= keys[j].bit;
    }
    return true;
}

static bool playing(th11_status state) {
    return state.loaded && state.menu == 0 && state.lives >= 0 && state.clock > 0;
}

static bool resumable(th11_status state) {
    return state.loaded && state.menu == 3 && state.cursor == 0 && state.lives >= 0 && state.clock >= 0 &&
           state.stage >= 1 && state.stage <= 7;
}

static bool sample(th11_session *session, th11_status *state, th11_snapshot *snapshot) {
    for (int i = 0; i < 4; ++i) {
        th11_status before;
        if (!success(th11_read_status(session, &before)))
            return false;
        if (!before.loaded || (before.menu == 0 && before.lives >= 0 && before.clock == 0))
            return fail("Stage not loaded");
        if (!success(th11_read_snapshot(session, snapshot)) || !success(th11_read_status(session, state)))
            return false;
        if (state->loaded && state->clock == before.clock && state->stage == before.stage &&
            state->menu == before.menu && state->cursor == before.cursor && state->lives == before.lives)
            return true;
    }
    return fail("Scene changed during every snapshot");
}

static void print_state(th11_status state) {
    printf("stage=%d clock=%d lives=%d loaded=%d", state.stage, state.clock, state.lives, state.loaded);
    if (state.cleared)
        printf(" cleared=1");
    if (state.loaded)
        printf(" menu=%d cursor=%d", state.menu, state.cursor);
    putchar('\n');
}

static bool toggle(th11_session *session, th11_status previous, bool resume) {
    th11_status state;
    ULONGLONG deadline;
    bool pressed;
    if (!success(th11_read_status(session, &state)))
        return false;
    if (state.stage != previous.stage || state.clock < previous.clock || !(resume ? resumable(state) : playing(state)))
        return fail("Unexpected scene before Escape");
    if (resume && cancelled())
        return false;
    pressed = success(th11_set_input(session, TH11_ESCAPE));
    if (pressed)
        Sleep(75);
    if (!success(th11_set_input(session, 0)) || !pressed)
        return false;
    deadline = GetTickCount64() + 1500;
    do {
        if (!success(th11_read_status(session, &state)))
            return false;
        if (state.stage != previous.stage || state.clock < previous.clock)
            return fail("Stage changed during Escape");
        if (resume ? playing(state) : resumable(state))
            return true;
        Sleep(3);
    } while (GetTickCount64() < deadline);
    return fail("Pause state did not change");
}

static bool step(th11_session *session, th11_status *previous, unsigned mask) {
    th11_status state;
    ULONGLONG started = GetTickCount64();
    ULONGLONG refresh = started + 50;
    bool advanced = false;
    if (!success(th11_read_status(session, &state)))
        return false;
    if (!playing(state) || state.stage != previous->stage || state.clock < previous->clock)
        return fail("Stage stopped or changed");
    /* The game may have advanced since the snapshot. Keep the latest
     * verified clock as the lower bound for sampling and cleanup. */
    *previous = state;
    if (!cancelled() && success(th11_set_input(session, mask))) {
        while (!cancelled()) {
            ULONGLONG now = GetTickCount64();
            if (now - started >= 30000) {
                fail("Stage clock stalled");
                break;
            }
            Sleep(now - started < 1000 ? 1 : 10);
            if (!success(th11_read_status(session, &state)))
                break;
            if (!state.loaded || state.stage != previous->stage || state.clock < previous->clock ||
                (state.menu != 0 && state.lives >= 0)) {
                fail("Stage stopped or changed");
                break;
            }
            if (state.lives < 0 || state.clock > previous->clock) {
                *previous = state;
                advanced = true;
                break;
            }
            if (now >= refresh) {
                if (!success(th11_set_input(session, mask)))
                    break;
                refresh = now + 50;
            }
        }
    }
    return success(th11_set_input(session, 0)) && advanced;
}

static bool hold(th11_session *session, th11_snapshot *snapshot, int steps, unsigned mask) {
    th11_status state, current;
    bool ok;
    if (!sample(session, &state, snapshot))
        return false;
    if (!resumable(state))
        return fail("Pause TH11 on Return to Game before starting");
    if (!success(th11_start(session)))
        return false;
    Sleep(150);
    ok = toggle(session, state, true) && sample(session, &current, snapshot);
    if (ok && (!playing(current) || current.stage != state.stage || current.clock < state.clock))
        ok = fail("Unexpected scene after resume");
    if (ok) {
        state = current;
        printf("clock=%d player=(%.2f, %.2f)\n", state.clock, snapshot->x, snapshot->y);
        for (int i = 0; i < steps; ++i) {
            ok = step(session, &state, mask) && sample(session, &current, snapshot);
            if (!ok)
                break;
            if (current.stage != state.stage || current.clock < state.clock ||
                (!playing(current) && current.lives >= 0)) {
                ok = fail("Stage stopped or changed");
                break;
            }
            state = current;
            if (state.lives < 0)
                break;
        }
        if (ok)
            printf("clock=%d player=(%.2f, %.2f)\n", state.clock, snapshot->x, snapshot->y);
    }
    /* Never send Escape into loading, a different stage or an unexpected menu. */
    if (!success(th11_set_input(session, 0)) || !success(th11_read_status(session, &current)))
        return false;
    if (playing(current) && current.stage == state.stage && current.clock >= state.clock &&
        !toggle(session, current, false))
        return false;
    return ok && !cancelled();
}

int main(int argc, char **argv) {
    const char *usage =
        "Usage: th11ctl state | snapshot | hold STEPS KEY [KEY ...]\n"
        "  STEPS: 1..600, paused on Return to Game\n"
        "  KEY: left right up down shoot focus bomb\n";
    th11_session *session = NULL;
    th11_snapshot snapshot;
    th11_status state;
    int steps = 0;
    unsigned mask = 0;
    bool ok;
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        fputs(usage, stdout);
        return 0;
    }
    if (!(argc == 2 && (!strcmp(argv[1], "snapshot") || !strcmp(argv[1], "state"))) &&
        !(argc >= 4 && !strcmp(argv[1], "hold") && parse_hold(argc - 2, argv + 2, &steps, &mask))) {
        fputs(usage, stderr);
        return 2;
    }
    if (!success(th11_open(&session)))
        return 1;
    th11_snapshot_init(&snapshot);
    if (steps) {
        ok = SetConsoleCtrlHandler(interrupt, TRUE) != 0;
        if (ok)
            ok = hold(session, &snapshot, steps, mask);
        else
            fail("Cannot install console interrupt handler");
        if (!success(th11_stop(session)))
            ok = false;
    }
    else if (!strcmp(argv[1], "state")) {
        ok = success(th11_read_status(session, &state));
        if (ok)
            print_state(state);
    }
    else {
        ok = sample(session, &state, &snapshot);
        if (ok) {
            print_state(state);
            printf("score_tens=%lu power=%d/%d player=(%.2f, %.2f) enemies=%zu bullets=%zu items=%zu lasers=%zu\n",
                   (unsigned long)snapshot.score, snapshot.power, snapshot.max_power, snapshot.x, snapshot.y,
                   snapshot.enemies.size, snapshot.bullets.size, snapshot.items.size, snapshot.lasers.size);
        }
    }
    th11_snapshot_destroy(&snapshot);
    th11_close(session);
    return ok ? 0 : 1;
}
