#include "../../../src/th15/internal.h"

static HWND active;
static int sent, reject;
static INPUT events[12];
static BYTE keyboard[256];
static bool attached, fail_attach, fail_detach, fail_restore;
static uint32_t flags, activated = 1;
static unsigned polls_until_active, notifications;
static ULONGLONG ticks;

static BOOL write_flags(HANDLE process, void *address, const void *data, size_t size) {
    uint32_t value;
    if (process != (HANDLE)2 || (uintptr_t)address != 0x4e7f08 || size != sizeof(value))
        return FALSE;
    memcpy(&value, data, sizeof(value));
    if (fail_restore && (value & 0x400))
        return FALSE;
    flags = value;
    return TRUE;
}

static BOOL notify_activation(HWND window, UINT message, WPARAM enabled) {
    if (window != (HWND)1 || message != WM_ACTIVATEAPP)
        return FALSE;
    notifications++;
    if (!enabled)
        activated = 0;
    return TRUE;
}

static BOOL attach(DWORD owner, DWORD target, BOOL connect) {
    if (owner != 2 || target != 3 || (connect ? fail_attach : fail_detach))
        return FALSE;
    attached = connect != FALSE;
    memset(keyboard, 0, sizeof(keyboard));
    return TRUE;
}

static BOOL set_keyboard(const BYTE *state) {
    if (!attached)
        return FALSE;
    memcpy(keyboard, state, sizeof(keyboard));
    return TRUE;
}

static bool read_memory(const th15_session *session, uintptr_t address, void *out, size_t size, th15_result *failure) {
    uint32_t value = flags;
    if (address == 0x519bc0) {
        if (notifications && polls_until_active && !--polls_until_active)
            activated = 1;
        value = activated;
    }
    (void)session;
    (void)failure;
    if (size != sizeof(value))
        return false;
    memcpy(out, &value, sizeof(value));
    return true;
}

static UINT record(const INPUT *input) {
    events[sent++] = *input;
    return sent != reject;
}

#define th15_owns_window(p, w) TRUE
#define GetForegroundWindow() active
#define IsIconic(w) FALSE
#define IsWindowVisible(w) TRUE
#define GetCurrentThreadId() 2u
#define GetWindowThreadProcessId(w, p) ((w) == (HWND)1 ? 3u : 4u)
#define AttachThreadInput(a, b, c) attach(a, b, c)
#define GetKeyboardState(s) (memcpy(s, keyboard, sizeof(keyboard)) != NULL)
#define SetKeyboardState(s) set_keyboard(s)
#define PeekMessageW(m, w, a, b, f) ((void)(m))
#define WaitForSingleObject(h, t) WAIT_TIMEOUT
#define th15_read_memory read_memory
#define OpenProcess(access, inherit, pid) ((HANDLE)2)
#define WriteProcessMemory(p, a, d, s, w) write_flags(p, a, d, s)
#define SendNotifyMessageW(w, m, a, b) notify_activation(w, m, a)
#define SendMessageTimeoutW(w, m, a, b, f, t, r) notify_activation(w, m, a)
#define GetTickCount64() ticks
#define Sleep(ms) ((void)(ticks += (ms)))
#define SendInput(n, input, size) record(input)
#define CreateMutexW(a, b, c) ((HANDLE)1)
#define GetLastError() 0
#define CloseHandle(h) ((void)(h))
#include "../../../src/th15/input.c"

#include "test.h"

static void reset_fixture(void) {
    active = NULL;
    sent = reject = 0;
    memset(events, 0, sizeof(events));
    memset(keyboard, 0, sizeof(keyboard));
    attached = fail_attach = fail_detach = fail_restore = false;
    flags = polls_until_active = notifications = 0;
    activated = 1;
    ticks = 0;
}

static void test_foreground_release_and_retry(test_context *test) {
    th15_session session = {.window = (HWND)1};
    reset_fixture();
    CHECK(th15_start(&session).tag == TH15_INPUT_UNAVAILABLE);
    active = session.window;
    CHECK(th15_start(&session).tag == TH15_OK);
    CHECK(th15_set_input(&session, TH15_LEFT | TH15_FOCUS).tag == TH15_OK);
    CHECK(sent == 2 && events[0].ki.wScan == 0x4b && events[1].ki.wScan == 0x2a);
    CHECK(events[0].ki.dwFlags == (KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY));
    CHECK(th15_set_input(&session, TH15_LEFT | TH15_FOCUS).tag == TH15_OK && sent == 2);
    active = NULL;
    CHECK(th15_set_input(&session, TH15_RIGHT).tag == TH15_INPUT_UNAVAILABLE);
    CHECK(!session.held && sent == 4 && (events[2].ki.dwFlags & events[3].ki.dwFlags & KEYEVENTF_KEYUP));
    active = session.window;
    reject = 6;
    CHECK(th15_set_input(&session, TH15_RIGHT | TH15_SHOOT).tag == TH15_WIN32_ERROR);
    CHECK(!session.held && sent == 7 && events[6].ki.wScan == 0x4d && (events[6].ki.dwFlags & KEYEVENTF_KEYUP));
    CHECK(th15_set_input(&session, TH15_LEFT).tag == TH15_OK);
    reject = 9;
    CHECK(th15_stop(&session).tag == TH15_WIN32_ERROR && session.lease && session.held);
    CHECK(th15_stop(&session).tag == TH15_OK && !session.lease && !session.held);
    CHECK(th15_stop(&session).tag == TH15_OK && sent == 10);
    (void)th15_stop(&session);
}

static void test_background_attachment_rollback(test_context *test) {
    th15_session session = {.window = (HWND)1};
    reset_fixture();
    active = (HWND)2;
    fail_attach = true;
    CHECK(th15_start_background(&session).tag == TH15_WIN32_ERROR && !session.lease && !attached);
    fail_attach = false;
    CHECK(th15_start_background(&session).tag == TH15_OK && attached && active == (HWND)2);
    CHECK(th15_set_input(&session, TH15_UP | TH15_SHOOT).tag == TH15_OK);
    CHECK(keyboard[VK_UP] == 0x80 && keyboard['Z'] == 0x80 && sent == 0);
    CHECK(th15_set_input(&session, 0x100).tag == TH15_INVALID_ARGUMENT);
    CHECK(!session.lease && !attached && !keyboard[VK_UP] && !keyboard['Z'] && sent == 0);
    CHECK(th15_start_background(&session).tag == TH15_OK);
    CHECK(th15_set_input(&session, TH15_LEFT).tag == TH15_OK);
    fail_detach = true;
    CHECK(th15_stop(&session).tag == TH15_WIN32_ERROR && session.lease && attached && !keyboard[VK_LEFT]);
    active = session.window;
    CHECK(th15_set_input(&session, TH15_RIGHT).tag == TH15_WIN32_ERROR && sent == 0 && !keyboard[VK_RIGHT]);
    fail_detach = false;
    CHECK(th15_stop(&session).tag == TH15_OK && !session.lease && !attached && !keyboard[VK_LEFT]);

    (void)th15_stop(&session);
}

static void test_activation_restore_and_timeout(test_context *test) {
    th15_session session = {.window = (HWND)1};
    reset_fixture();
    active = (HWND)2;
    flags = 0x4603;
    activated = 0;
    polls_until_active = 3;
    CHECK(th15_start_background(&session).tag == TH15_OK);
    CHECK(activated && ticks == 6 && notifications == 1 && flags == 0x4203);
    fail_restore = true;
    CHECK(th15_stop(&session).tag == TH15_WIN32_ERROR && !attached && session.lease);
    CHECK(th15_set_input(&session, TH15_RIGHT).tag == TH15_WIN32_ERROR && sent == 0);
    fail_restore = false;
    CHECK(th15_stop(&session).tag == TH15_OK && !session.lease && flags == 0x4603 && !activated);

    ticks = notifications = 0;
    CHECK(th15_start_background(&session).tag == TH15_INPUT_UNAVAILABLE);
    CHECK(ticks == 250 && notifications == 2 && flags == 0x4603 && !session.lease && !attached);
    (void)th15_stop(&session);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_foreground_release_and_retry);
    RUN_TEST(&context, test_background_attachment_rollback);
    RUN_TEST(&context, test_activation_restore_and_timeout);
    return test_result(&context);
}
