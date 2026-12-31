/* Drive the CLI against a deterministic keyboard and scene, never a game. */
#include "auto_th15/auto_th15.h"

#include <stdio.h>
#include <stdlib.h>

struct th15_session {
    th15_status state;
    unsigned mask;
    int escapes, presses, foreground_starts, background_starts;
    bool change_stage, fail_poll, reset_clock, partial_rollback, ignore_first_escape;
};

static th15_result fake_start(th15_session *session) {
    session->foreground_starts++;
    return (th15_result){.tag = TH15_OK};
}

static th15_result fake_background(th15_session *session) {
    session->background_starts++;
    return (th15_result){.tag = TH15_OK};
}

static th15_result fake_input(th15_session *session, unsigned mask) {
    session->mask = mask;
    if (mask == TH15_SHOOT && session->state.menu == 1) {
        session->state.menu = 0;
        session->state.clock++;
    }
    else if (mask == TH15_ESCAPE) {
        session->escapes++;
        if (!session->ignore_first_escape || session->escapes > 1)
            session->state.menu = 1;
    }
    else if (mask) {
        session->presses++;
        session->state.clock = session->reset_clock ? 45 : session->state.clock + 1;
        if (session->partial_rollback && session->presses == 2)
            session->state.clock -= 2;
        if (session->change_stage)
            session->state.stage++;
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result fake_status(const th15_session *session, th15_status *state) {
    *state = session->state;
    if (session->fail_poll && session->mask == TH15_LEFT)
        return (th15_result){.tag = TH15_NOT_LOADED};
    return (th15_result){.tag = TH15_OK};
}

static th15_result fake_snapshot(const th15_session *session, th15_snapshot *snapshot) {
    (void)session;
    (void)snapshot;
    return (th15_result){.tag = TH15_OK};
}

#define th15_start fake_start
#define th15_start_background fake_background
#define th15_read_snapshot_with_items fake_snapshot
#define th15_set_input fake_input
#define th15_read_status fake_status
#define th15_read_snapshot fake_snapshot
#define main cli_main
#include "../../../tools/th15/th15ctl.c"
#undef main

#include "test.h"

static void test_hold_arguments(test_context *test) {
    char *args[] = {"600", "left", "focus", "shoot"};
    int steps = 0;
    unsigned mask = 0;
    InterlockedExchange(&interrupted, 0);
    CHECK(parse_hold(4, args, &steps, &mask));
    CHECK(steps == 600 && mask == (TH15_LEFT | TH15_FOCUS | TH15_SHOOT));
    CHECK(!parse_hold(1, args, &steps, &mask));
    args[0] = "601";
    CHECK(!parse_hold(4, args, &steps, &mask));
    args[0] = "0";
    CHECK(!parse_hold(4, args, &steps, &mask));
    args[0] = "1x";
    CHECK(!parse_hold(4, args, &steps, &mask));
    args[0] = "1";
    args[1] = "escape";
    CHECK(!parse_hold(4, args, &steps, &mask));
}

static void test_hold_pause_and_failure_cleanup(test_context *test) {
    th15_snapshot snapshot = {0};
    th15_status paused = {.loaded = true, .stage = 1, .clock = 50, .menu = 1, .mode = 0x100, .page = 6};
    th15_session session = {.state = paused};
    InterlockedExchange(&interrupted, 0);
    session.state.mode = 0;
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    session.state = paused;
    session.state.difficulty = -1;
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    session.state = paused;
    session.state.difficulty = 4;
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    session.state = paused;
    session.state.page = 7;
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    session.state = paused;
    session.state.cursor = 1;
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    CHECK(!session.escapes && !session.presses);
    for (int difficulty = 0; difficulty <= 3; ++difficulty) {
        session = (th15_session){.state = paused};
        session.state.difficulty = difficulty;
        CHECK(hold(&session, &snapshot, 2, TH15_LEFT, true));
        CHECK(session.background_starts == 1 && !session.foreground_starts);
        CHECK(session.escapes == 1 && session.presses == 2 && !session.mask);
    }
    session = (th15_session){.state = paused};
    CHECK(hold(&session, &snapshot, 2, TH15_LEFT, true));
    CHECK(session.background_starts == 1 && !session.foreground_starts);
    CHECK(session.escapes == 1 && session.presses == 2 && !session.mask);
    session = (th15_session){.state = paused, .ignore_first_escape = true};
    CHECK(hold(&session, &snapshot, 2, TH15_LEFT, true));
    CHECK(session.escapes == 2 && !session.mask && session.state.menu == 1);
    session = (th15_session){.state = paused, .fail_poll = true};
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    CHECK(session.escapes == 1 && session.presses == 1 && !session.mask);
    session = (th15_session){.state = paused, .change_stage = true};
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    CHECK(!session.escapes && session.presses == 1 && !session.mask);
}

static void test_clock_rollback_and_interrupt(test_context *test) {
    th15_snapshot snapshot = {0};
    th15_status paused = {.loaded = true, .stage = 1, .clock = 50, .menu = 1, .mode = 0x100, .page = 6};
    th15_session session = {.state = paused};
    InterlockedExchange(&interrupted, 0);
    session = (th15_session){.state = paused, .reset_clock = true};
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    CHECK(session.escapes == 1 && session.presses == 1 && !session.mask);
    session = (th15_session){.state = paused};
    session.partial_rollback = true;
    CHECK(!hold(&session, &snapshot, 4, TH15_LEFT, false));
    CHECK(session.escapes == 1 && session.presses == 2 && !session.mask);
    session = (th15_session){.state = paused};
    CHECK(interrupt(CTRL_C_EVENT) && cancelled());
    CHECK(!hold(&session, &snapshot, 2, TH15_LEFT, false));
    CHECK(!session.escapes && !session.presses && !session.mask);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_hold_arguments);
    RUN_TEST(&context, test_hold_pause_and_failure_cleanup);
    RUN_TEST(&context, test_clock_rollback_and_interrupt);
    return test_result(&context);
}
