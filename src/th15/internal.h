#ifndef AUTO_TH15_INTERNAL_H
#define AUTO_TH15_INTERNAL_H

#include "auto_th15/auto_th15.h"
#include <windows.h>

struct th15_session {
    HANDLE process;
    HWND window;
    unsigned held;
    HANDLE lease;
    HANDLE polling_writer;
    DWORD polling_owner, polling_target;
    bool background, polling_stopping, restore_directinput, polling_activated;
};

bool th15_owns_window(HANDLE process, HWND window);
bool th15_read_memory(const th15_session *session, uintptr_t address, void *out, size_t size, th15_result *failure);

#endif
