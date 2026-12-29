#include "internal.h"
#include <stdlib.h>
#include "../common/verified_window.h"

static const BYTE TH11_SHA256[] = {
    0x29, 0x78, 0xB1, 0x7F, 0x61, 0x84, 0xD1, 0x00, 0xD2, 0x49, 0xD4, 0x31, 0x13, 0x48, 0xDD, 0x30,
    0xC5, 0xC3, 0x2E, 0xC7, 0x5C, 0x01, 0x4B, 0x66, 0x7A, 0x52, 0x5B, 0x79, 0x7D, 0x3D, 0x88, 0x13,
};

bool th11_owns_window(HANDLE process, HWND window) {
    return owns_window(process, window);
}

th11_result th11_open(th11_session **out) {
    window_search search = {.name = L"th11.exe", .digest = TH11_SHA256};
    th11_session *session;
    if (!out)
        return (th11_result){.tag = TH11_INVALID_ARGUMENT};
    *out = NULL;
    session = calloc(1, sizeof(*session));
    if (!session)
        return (th11_result){.tag = TH11_NO_MEMORY};
    if (!EnumWindows(find_window, (LPARAM)&search) && !search.process) {
        DWORD error = GetLastError();
        free(session);
        return (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = error};
    }
    if (!search.process) {
        free(session);
        return (th11_result){.tag = TH11_NOT_FOUND};
    }
    session->process = search.process;
    search.process = NULL;
    session->window = search.window;
    *out = session;
    session = NULL;
    return (th11_result){.tag = TH11_OK};
}

/* The named mutex admits only one owner, so only one session can ever
 * transfer a failed lease here. No further attaches can succeed until the
 * runtime unloads. atexit has no user-data slot. */
static HANDLE quarantined_lease;

static void release_quarantine(void) {
    CloseHandle(quarantined_lease);
}

void th11_close(th11_session *session) {
    if (!session)
        return;
    if (th11_stop(session).tag == TH11_DETACH_FAILED) {
        quarantined_lease = session->lease;
        session->lease = NULL;
        /* If registration fails, let Windows reclaim it at process exit. */
        atexit(release_quarantine);
    }
    CloseHandle(session->process);
    free(session);
}

bool th11_read_memory(const th11_session *session, uintptr_t address, void *out, size_t size, th11_result *failure) {
    if (!ReadProcessMemory(session->process, (const void *)address, out, size, NULL)) {
        DWORD error = GetLastError();
        if (failure)
            *failure = (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = error};
        return false;
    }
    return true;
}
