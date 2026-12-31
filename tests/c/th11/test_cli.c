/* Drive the CLI against a deterministic keyboard and scene, never a game. */
#include "auto_th11/auto_th11.h"

#include <stdio.h>
#include <stdlib.h>

struct th11_session {
    th11_status state;
    unsigned mask;
    int escapes, presses;
    bool change_stage, fail_poll, reset_clock;
};

static th11_result fake_start(th11_session *session) {
    (void)session;
    return (th11_result){.tag = TH11_OK};
}

static th11_result fake_input(th11_session *session, unsigned mask) {
    session->mask = mask;
    if (mask == TH11_ESCAPE) {
        session->escapes++;
        session->state.menu = session->state.menu == 3 ? 0 : 3;
    }
    else if (mask) {
        session->presses++;
        session->state.clock = session->reset_clock ? 51 : session->state.clock + 1;
        if (session->change_stage)
            session->state.stage++;
    }
    return (th11_result){.tag = TH11_OK};
}

static th11_result fake_status(const th11_session *session, th11_status *state) {
    *state = session->state;
    if (session->fail_poll && session->mask == TH11_LEFT)
        return (th11_result){.tag = TH11_NOT_LOADED};
    return (th11_result){.tag = TH11_OK};
}

static th11_result fake_snapshot(const th11_session *session, th11_snapshot *snapshot) {
    (void)session;
    (void)snapshot;
    return (th11_result){.tag = TH11_OK};
}

#define th11_start fake_start
#define th11_set_input fake_input
#define th11_read_status fake_status
#define th11_read_snapshot fake_snapshot
#define main cli_main
#include "../../../tools/th11/th11ctl.c"
#undef main

#include "test.h"

static void test_hold_arguments(test_context *test) {
    char *args[] = {"600", "left", "focus", "shoot"};
    int steps = 0;
    unsigned mask = 0;
    InterlockedExchange(&interrupted, 0);
    CHECK(parse_hold(4, args, &steps, &mask));
    CHECK(steps == 600 && mask == (TH11_LEFT | TH11_FOCUS | TH11_SHOOT));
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
    th11_snapshot snapshot = {0};
    th11_status paused = {.loaded = true, .stage = 1, .clock = 50, .menu = 3};
    th11_session session = {.state = paused};
    InterlockedExchange(&interrupted, 0);
    session.state.cursor = 1;
    CHECK(!hold(&session, &snapshot, 2, TH11_LEFT));
    CHECK(!session.escapes && !session.presses);
    session.state = paused;
    CHECK(hold(&session, &snapshot, 2, TH11_LEFT));
    CHECK(session.escapes == 2 && session.presses == 2 && !session.mask);
    session = (th11_session){.state = paused, .fail_poll = true};
    CHECK(!hold(&session, &snapshot, 2, TH11_LEFT));
    CHECK(session.escapes == 2 && session.presses == 1 && !session.mask);
    session = (th11_session){.state = paused, .change_stage = true};
    CHECK(!hold(&session, &snapshot, 2, TH11_LEFT));
    CHECK(session.escapes == 1 && session.presses == 1 && !session.mask);
}

static void test_clock_rollback_and_interrupt(test_context *test) {
    th11_status paused = {.loaded = true, .stage = 1, .clock = 50, .menu = 3};
    th11_session session = {.state = paused};
    InterlockedExchange(&interrupted, 0);
    /* The game advanced from the sampled 50 to 55 before the press. */
    session = (th11_session){.state = paused};
    session.state.menu = 0;
    session.state.clock = 55;
    session.reset_clock = true;
    CHECK(!step(&session, &paused, TH11_LEFT));
    CHECK(paused.clock == 55 && session.state.clock == 51 && !session.mask);
    CHECK(interrupt(CTRL_C_EVENT) && cancelled());
    CHECK(!step(&session, &session.state, TH11_LEFT));
    CHECK(session.presses == 1 && !session.mask);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_hold_arguments);
    RUN_TEST(&context, test_hold_pause_and_failure_cleanup);
    RUN_TEST(&context, test_clock_rollback_and_interrupt);
    return test_result(&context);
}
