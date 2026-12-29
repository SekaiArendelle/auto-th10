/* TH15 foreground diagnostics. No automatic focus changes. */
#include "auto_th15/auto_th15.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Only main owns the input reservation; notify it on console interruption. */
static volatile LONG interrupted;

static BOOL WINAPI interrupt(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT && event != CTRL_CLOSE_EVENT)
        return FALSE;
    InterlockedExchange(&interrupted, 1);
    /* Returning from CTRL_CLOSE_EVENT terminates the process. Give main a
     * bounded chance to release, pause and stop before Windows does so. */
    if (event == CTRL_CLOSE_EVENT)
        Sleep(3000);
    return TRUE;
}

static bool cancelled(void) {
    return InterlockedCompareExchange(&interrupted, 0, 0) != 0;
}

static bool fail(const char *message) {
    fprintf(stderr, "th15ctl: %s\n", message);
    return false;
}

static bool success(th15_result result) {
    switch (result.tag) {
    case TH15_OK:
        return true;
    case TH15_INVALID_ARGUMENT:
        return fail("Invalid argument");
    case TH15_INVALID_SESSION:
        return fail("Invalid session");
    case TH15_NO_MEMORY:
        return fail("Out of memory");
    case TH15_NOT_FOUND:
        return fail("No accessible supported th15.exe window");
    case TH15_WIN32_ERROR:
        fprintf(stderr, "th15ctl: Win32 error %lu\n", (unsigned long)result.value.win32_error);
        return false;
    case TH15_NOT_LOADED:
        return fail("Stage not loaded");
    case TH15_INVALID_DATA:
    case TH15_INPUT_UNAVAILABLE:
        return fail(result.value.message);
    }
    return fail("Unknown TH15 error");
}

static bool parse_hold(int argc, char **argv, int *steps, unsigned *mask) {
    const struct {
        const char *name;
        unsigned bit;
    } keys[] = {{"left", TH15_LEFT},   {"right", TH15_RIGHT}, {"up", TH15_UP},    {"down", TH15_DOWN},
                {"shoot", TH15_SHOOT}, {"focus", TH15_FOCUS}, {"bomb", TH15_BOMB}};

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

static bool supported(th15_status state) {
    return state.loaded && state.difficulty >= 0 && state.difficulty <= 3 && state.mode == 0x100 && state.stage >= 1 &&
           state.stage <= 6;
}

static bool playing(th15_status state) {
    return supported(state) && state.menu == 0 && state.clock > 0;
}

static bool resumable(th15_status state) {
    return supported(state) && state.menu == 1 && state.page == 6 && state.cursor == 0 && state.clock >= 0;
}

static bool sample(th15_session *session, th15_status *state, th15_snapshot *snapshot, bool include_items) {
    for (int i = 0; i < 4; ++i) {
        th15_status before;
        if (!success(th15_read_status(session, &before)))
            return false;
        if (!before.loaded || (before.menu == 0 && before.clock == 0))
            return fail("Stage not loaded");
        if (!success(include_items ? th15_read_snapshot_with_items(session, snapshot)
                                   : th15_read_snapshot(session, snapshot)) ||
            !success(th15_read_status(session, state)))
            return false;
        if (state->loaded && state->clock == before.clock && state->stage == before.stage &&
            state->menu == before.menu && state->cursor == before.cursor && state->page == before.page &&
            state->chapter == before.chapter && state->mode == before.mode && state->difficulty == before.difficulty)
            return true;
    }
    return fail("Scene changed during every snapshot");
}

static void print_state(th15_status state) {
    printf("stage=%d chapter=%d difficulty=%d mode=0x%x clock=%d loaded=%d", state.stage, state.chapter,
           state.difficulty, state.mode, state.clock, state.loaded);
    if (state.loaded)
        printf(" menu=%d page=%d cursor=%d", state.menu, state.page, state.cursor);
    putchar('\n');
}

static bool toggle(th15_session *session, th15_status previous, bool resume) {
    th15_status state;
    const ULONGLONG deadline = GetTickCount64() + 1500;
    do {
        ULONGLONG wait_until;
        bool pressed;
        if (!success(th15_read_status(session, &state)))
            return false;
        if (state.stage != previous.stage || state.clock < previous.clock ||
            !(resume ? resumable(state) : playing(state)))
            return fail("Unexpected scene before pause transition");
        if (resume && cancelled())
            return false;
        pressed = success(th15_set_input(session, resume ? TH15_SHOOT : TH15_ESCAPE));
        if (pressed)
            Sleep(75);
        if (!success(th15_set_input(session, 0)) || !pressed)
            return false;
        wait_until = resume ? deadline : GetTickCount64() + 225;
        do {
            if (!success(th15_read_status(session, &state)))
                return false;
            if (state.stage != previous.stage || state.clock < previous.clock || !supported(state))
                return fail("Stage changed during pause transition");
            if (resume ? (playing(state) && state.clock > previous.clock) : resumable(state))
                return true;
            Sleep(3);
        } while (GetTickCount64() < wait_until);
        /* A chapter transition can consume Escape. Retry only while the
         * game is still running; never send another Escape into a menu. */
    } while (!resume && playing(state) && GetTickCount64() < deadline);
    return fail("Pause state did not change");
}

static bool hold(th15_session *session, th15_snapshot *snapshot, int steps, unsigned mask, bool background) {
    th15_status state, current;
    ULONGLONG deadline;
    bool ok;
    if (!sample(session, &state, snapshot, false) || !resumable(state))
        return fail("Pause TH15 Pointdevice (Easy-Lunatic) on Return to Game before starting");
    if (!success(background ? th15_start_background(session) : th15_start(session)))
        return false;
    ok = toggle(session, state, true) && sample(session, &current, snapshot, false);
    if (ok) {
        ok = playing(current) && current.stage == state.stage && current.chapter == state.chapter &&
             current.clock >= state.clock;
        if (ok)
            state = current;
        printf("clock=%d player=(%.2f, %.2f)\n", state.clock, snapshot->x, snapshot->y);
    }
    deadline = GetTickCount64() + 2000 + (ULONGLONG)steps * 50;
    while (ok && !cancelled() && (int64_t)current.clock - state.clock < steps) {
        const int previous_clock = current.clock;
        if (GetTickCount64() >= deadline) {
            ok = fail("Stage clock stalled");
            break;
        }
        ok = success(th15_set_input(session, mask));
        if (ok) {
            Sleep(2);
            ok = success(th15_read_status(session, &current)) && playing(current) && current.stage == state.stage &&
                 current.clock >= previous_clock && current.chapter == state.chapter;
        }
    }
    if (!success(th15_set_input(session, 0)) || !success(th15_read_status(session, &current)))
        return false;
    if (playing(current) && current.stage == state.stage && !toggle(session, current, false))
        return false;
    if (!ok || cancelled() || !sample(session, &current, snapshot, false) || !resumable(current))
        return fail("Hold interrupted or scene changed");
    printf("clock=%d player=(%.2f, %.2f)\n", current.clock, snapshot->x, snapshot->y);
    return true;
}

int main(int argc, char **argv) {
    const char *usage =
        "Usage: th15ctl state | snapshot | hold [--background] STEPS KEY [KEY ...]\n"
        "  STEPS: 1..600 stage frames, Pointdevice (Easy-Lunatic), paused on Return to Game\n"
        "  KEY: left right up down shoot focus bomb\n";
    th15_session *session = NULL;
    th15_snapshot snapshot;
    th15_status state;
    int steps = 0;
    unsigned mask = 0;
    bool ok;
    const bool background = argc > 2 && !strcmp(argv[1], "hold") && !strcmp(argv[2], "--background");
    const int first = background ? 3 : 2;
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        fputs(usage, stdout);
        return 0;
    }
    if (!(argc == 2 && (!strcmp(argv[1], "snapshot") || !strcmp(argv[1], "state"))) &&
        !(argc >= first + 2 && !strcmp(argv[1], "hold") && parse_hold(argc - first, argv + first, &steps, &mask))) {
        fputs(usage, stderr);
        return 2;
    }
    if (!success(th15_open(&session)))
        return 1;
    th15_snapshot_init(&snapshot);
    if (steps) {
        ok = SetConsoleCtrlHandler(interrupt, TRUE) != 0;
        if (ok)
            ok = hold(session, &snapshot, steps, mask, background);
        else
            fail("Cannot install console interrupt handler");
        if (!success(th15_stop(session)))
            ok = false;
    }
    else if (!strcmp(argv[1], "state")) {
        ok = success(th15_read_status(session, &state));
        if (ok)
            print_state(state);
    }
    else {
        ok = sample(session, &state, &snapshot, true);
        if (ok) {
            print_state(state);
            printf(
                "score_tens=%lu power=%d/%d player=(%.2f, %.2f) base_radius=%.2f raw_lives=%d bombs=%d "
                "player_state=%d age=%d immunity=%d bomb_gate=%d enemies=%zu "
                "contacts=%zu bullets=%zu lasers=%zu items=%zu\n",
                (unsigned long)snapshot.score, snapshot.power, snapshot.max_power, snapshot.x, snapshot.y,
                snapshot.base_radius, snapshot.lives, snapshot.bombs, snapshot.player_state, snapshot.state_age,
                snapshot.invulnerability, snapshot.bomb_gate, snapshot.enemies.size, snapshot.contacts.size,
                snapshot.bullets.size, snapshot.lasers.size, snapshot.items.size);
        }
    }
    th15_snapshot_destroy(&snapshot);
    th15_close(session);
    return ok ? 0 : 1;
}
