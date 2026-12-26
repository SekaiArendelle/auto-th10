#ifndef AUTO_TH11_INTERNAL_H
#define AUTO_TH11_INTERNAL_H

#include "auto_th11/auto_th11.h"
#include <windows.h>

struct th11_session {
    HANDLE process;
    HWND window;
    DWORD owner;
    DWORD target;
    HANDLE lease;
};

bool th11_owns_window(HANDLE process, HWND window);
bool th11_read_memory(const th11_session *session, uintptr_t address, void *out, size_t size, th11_result *failure);
th11_result th11_keyboard_state(const th11_session *session, bool *polling);

#endif
