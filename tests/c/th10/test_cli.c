/* Exercise the real dispatcher without opening a game or installing a console
 * handler. The trace lets CTest check cleanup even on nonzero exits. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static BOOL register_handler(PHANDLER_ROUTINE handler, BOOL add);

#define th10_open fake_open
#define th10_close fake_close
#define th10_focus fake_focus
#define th10_enable_background_input fake_enable
#define th10_set_input fake_input
#define th10_read_snapshot fake_snapshot
#define SetConsoleCtrlHandler register_handler
#define Sleep(ms) ((void)(ms))

/* Exercise both a prior include and a collision with the caller's macros. */
#include "../../../tools/th10/macros.h"
#undef TH10_UNREACHABLE
#define TH10_UNREACHABLE 17
#define RETURN_TAG_NAME 23
#include "../../../tools/th10/th10ctl.c"
#if TH10_UNREACHABLE != 17 || RETURN_TAG_NAME != 23
    #error "th10ctl did not restore the original macros"
#endif
#undef RETURN_TAG_NAME
#undef TH10_UNREACHABLE

struct th10_session {
    uint32_t mask;
};

static bool scenario(const char *name) {
    const char *mode = getenv("TH10_TEST_SCENARIO");
    return mode != NULL && strcmp(mode, name) == 0;
}

static BOOL register_handler(PHANDLER_ROUTINE handler, BOOL add) {
    if (scenario("handler_error")) {
        SetLastError(ERROR_ACCESS_DENIED);
        return FALSE;
    }
    return handler == console_control_handler && add;
}

th10_open_result fake_open(void) {
    th10_open_result result = {.tag = TH10_OPEN_WINDOW_NOT_FOUND};

    puts("@open");
    if (!scenario("missing")) {
        result.value.session = calloc(1, sizeof(th10_session));
        result.tag = result.value.session ? TH10_OPEN_SUCCESS : TH10_OPEN_OUT_OF_MEMORY;
    }
    return result;
}

th10_snapshot_result fake_snapshot(th10_session *session, th10_snapshot *snapshot) {
    (void)session;
    /* A partial read must never be projected as a successful snapshot. */
    snapshot->score = 123;
    return (th10_snapshot_result){
        .tag = TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED,
        .value.list_limit_exceeded =
            {
                .array = scenario("list_lasers") ? TH10_SNAPSHOT_ENEMY_LASERS : TH10_SNAPSHOT_ENEMIES,
                .limit = 4096,
                .unread_node = 0x1234ABCD,
            },
    };
}

th10_close_result fake_close(th10_session *session) {
    th10_close_result result = {.tag = scenario("close_error") ? TH10_CLOSE_HANDLE_FAILED : TH10_CLOSE_SUCCESS};

    printf("@close:%lu\n", (unsigned long)session->mask);
    free(session);
    return result;
}

th10_focus_result fake_focus(th10_session *session) {
    th10_focus_result result = {.tag = session ? TH10_FOCUS_SUCCESS : TH10_FOCUS_INVALID_SESSION};
    puts("@focus");
    return result;
}

th10_input_result fake_enable(th10_session *session) {
    th10_input_result result = {.tag = session ? TH10_INPUT_SUCCESS : TH10_INPUT_INVALID_SESSION};
    puts("@enable");
    return result;
}

th10_input_result fake_input(th10_session *session, uint32_t mask) {
    th10_input_result result = {.tag = TH10_INPUT_SUCCESS};

    printf("@input:%lu\n", (unsigned long)mask);
    if ((scenario("refresh_error") && mask != TH10_ACTION_NONE && session->mask == mask) ||
        (mask == TH10_ACTION_NONE && (scenario("release_error") || scenario("interrupt_release_error")))) {
        result.tag = TH10_INPUT_SEND_FAILED;
        return result;
    }
    session->mask = mask;
    if (mask != TH10_ACTION_NONE && (scenario("interrupt") || scenario("interrupt_release_error"))) {
        console_control_handler(CTRL_C_EVENT);
    }
    return result;
}
