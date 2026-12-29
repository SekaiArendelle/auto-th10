#include "internal.h"
#include <stdlib.h>
#include "../common/verified_window.h"

static const BYTE TH15_SHA256[] = {
    0x67, 0xA6, 0x42, 0x35, 0x7C, 0x87, 0x77, 0x08, 0x9F, 0x46, 0x8A, 0xAB, 0x9C, 0x7A, 0x0A, 0xE3,
    0x46, 0xEB, 0xDB, 0x62, 0x84, 0x9D, 0x84, 0x2A, 0x7B, 0x7B, 0x18, 0xD1, 0xE6, 0x91, 0x03, 0x64,
};

bool th15_owns_window(HANDLE process, HWND window) {
    return owns_window(process, window);
}

th15_result th15_open(th15_session **out) {
    window_search search = {.name = L"th15.exe", .digest = TH15_SHA256};
    th15_session *session;
    if (!out)
        return (th15_result){.tag = TH15_INVALID_ARGUMENT};
    *out = NULL;
    session = calloc(1, sizeof(*session));
    if (!session)
        return (th15_result){.tag = TH15_NO_MEMORY};
    if (!EnumWindows(find_window, (LPARAM)&search) && !search.process) {
        DWORD error = GetLastError();
        free(session);
        return (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = error};
    }
    if (!search.process) {
        free(session);
        return (th15_result){.tag = TH15_NOT_FOUND};
    }
    session->process = search.process;
    search.process = NULL;
    session->window = search.window;
    *out = session;
    session = NULL;
    return (th15_result){.tag = TH15_OK};
}

void th15_close(th15_session *session) {
    if (!session)
        return;
    if (th15_stop(session).tag != TH15_OK && th15_stop(session).tag != TH15_OK && session->lease)
        CloseHandle(session->lease);
    if (session->polling_writer)
        CloseHandle(session->polling_writer);
    CloseHandle(session->process);
    free(session);
}

bool th15_read_memory(const th15_session *session, uintptr_t address, void *out, size_t size, th15_result *failure) {
    if (!ReadProcessMemory(session->process, (const void *)address, out, size, NULL)) {
        DWORD error = GetLastError();
        if (failure)
            *failure = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = error};
        return false;
    }
    return true;
}
