/* Exercise setup rollback and lease ownership without a window or keyboard queue. */
#include "../../../src/th11/internal.h"
#include <stdlib.h>

static int lease, process, leases, closed_processes;
static bool attached, fail_detach;
static void (*shutdown_hook)(void);

static HANDLE acquire(void) {
    SetLastError(leases ? ERROR_ALREADY_EXISTS : ERROR_SUCCESS);
    ++leases;
    return &lease;
}

static void release(HANDLE handle) {
    if (handle == &lease)
        --leases;
    if (handle == &process)
        ++closed_processes;
}

static BOOL attach(BOOL enable) {
    if (!enable && fail_detach)
        return FALSE;
    attached = enable != FALSE;
    return TRUE;
}

th11_result th11_keyboard_state(const th11_session *session, bool *polling) {
    *polling = true;
    return (th11_result){.tag = session->owner ? TH11_WIN32_ERROR : TH11_OK};
}

#define CreateMutexW(a, b, c) acquire()
#define CloseHandle(h) release(h)
#define GetForegroundWindow() ((HWND) & process)
#define GetCurrentThreadId() 1u
#define GetWindowThreadProcessId(w, p) ((void)(w), (void)(p), 2u)
#define WaitForSingleObject(h, t) ((void)(h), WAIT_TIMEOUT)
#define IsIconic(w) FALSE
#define IsWindowVisible(w) TRUE
#define AttachThreadInput(a, b, c) attach(c)
#define SendMessageTimeoutW(a, b, c, d, e, f, g) ((void)(a), (void)(c), 1)
#define GetKeyboardState(keys) FALSE
#define SetKeyboardState(keys) FALSE
#define atexit(callback) (shutdown_hook = (callback))
#ifdef PeekMessageW
    #undef PeekMessageW
#endif
#define PeekMessageW(msg, w, a, b, c) ((void)(msg))
#include "../../../src/th11/session.c"
#define th11_owns_window(p, w) TRUE
#include "../../../src/th11/input.c"

#include "test.h"

static void test_failed_detach_retains_lease(test_context *test) {
    th11_session *session = calloc(1, sizeof(*session));
    th11_session other = {.process = &process, .window = (HWND)&process};
    REQUIRE(session);
    *session = other;
    CHECK(th11_start(session).tag == TH11_WIN32_ERROR);
    CHECK(!attached && !leases && !session->owner);
    fail_detach = true;
    CHECK(th11_start(session).tag == TH11_DETACH_FAILED);
    CHECK(attached && leases == 1 && session->owner && session->lease);
    CHECK(th11_start(&other).tag == TH11_INPUT_UNAVAILABLE && leases == 1);
    fail_detach = false;
    CHECK(th11_stop(session).tag == TH11_OK && !attached && !leases);
    fail_detach = true;
    CHECK(th11_start(session).tag == TH11_DETACH_FAILED);
    th11_close(session);
    CHECK(attached && closed_processes == 1 && leases == 1 && shutdown_hook);
    CHECK(th11_start(&other).tag == TH11_INPUT_UNAVAILABLE && leases == 1);
    if (shutdown_hook)
        shutdown_hook();
    CHECK(!leases);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_failed_detach_retains_lease);
    return test_result(&context);
}
