#include "internal.h"
#include "keyboard.h"

static th11_result unavailable(const char *message) {
    return (th11_result){.tag = TH11_INPUT_UNAVAILABLE, .value.message = message};
}

/* Only attach to the verified game thread. WM_ACTIVATEAPP controls TH11's
 * own polling flag; it does not move the foreground window. */
/* Do not leave a synthetic deactivation queued behind a real activation. */
static bool notify_polling(HWND window, bool enabled) {
    return SendMessageTimeoutW(window, WM_ACTIVATEAPP, enabled, 0, SMTO_ABORTIFHUNG | SMTO_BLOCK, 250, NULL) != 0;
}

th11_result th11_stop(th11_session *self) {
    bool ok = true;
    if (!self)
        return (th11_result){.tag = TH11_INVALID_SESSION};
    if (self->owner != 0) {
        /* Detaching resets keyboard state. Never write to the shared queue
         * during cleanup: the user may already have switched to TH11. */
        if (!AttachThreadInput(self->owner, self->target, FALSE) &&
            WaitForSingleObject(self->process, 0) != WAIT_OBJECT_0) {
            return (th11_result){.tag = TH11_DETACH_FAILED}; /* Keep the lease and thread IDs for a close retry. */
        }
        self->owner = 0;
        if (th11_owns_window(self->process, self->window) && !game_is_foreground(self->target)) {
            ok = notify_polling(self->window, false);
            /* A real activation may have raced the bounded send. */
            if (GetForegroundWindow() == self->window && th11_owns_window(self->process, self->window)) {
                ok = notify_polling(self->window, true);
            }
        }
    }
    if (self->lease != NULL) {
        CloseHandle(self->lease);
        self->lease = NULL;
    }
    if (!ok)
        return unavailable("Failed to detach TH11 input");
    return (th11_result){.tag = TH11_OK};
}

static th11_result update_keyboard(th11_session *self, unsigned mask) {
    HWND active = GetForegroundWindow();
    DWORD thread = active ? GetWindowThreadProcessId(active, NULL) : 0;
    BYTE keys[256];
    bool polling;
    th11_result result;
    if (!th11_owns_window(self->process, self->window) || !IsWindowVisible(self->window) || IsIconic(self->window) ||
        GetWindowThreadProcessId(self->window, NULL) != self->target ||
        !queue_allowed(self->owner, self->target, thread, active == self->window)) {
        return unavailable("TH11 window or input queue unavailable");
    }
    result = th11_keyboard_state(self, &polling);
    if (result.tag != TH11_OK)
        return result;
    /* Recover a focus loss or a stale deactivation in either focus state. */
    if (!polling && !notify_polling(self->window, true)) {
        return unavailable("TH11 keyboard activation failed");
    }
    if (!GetKeyboardState(keys)) {
        return (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = GetLastError()};
    }
    apply_action(keys, mask);
    if (!SetKeyboardState(keys)) {
        return (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = GetLastError()};
    }
    return (th11_result){.tag = TH11_OK};
}

th11_result th11_start(th11_session *self) {
    MSG msg;
    bool polling;
    th11_result result;
    HWND active = GetForegroundWindow();
    DWORD owner = GetCurrentThreadId();
    if (!self)
        return (th11_result){.tag = TH11_INVALID_SESSION};
    if (self->owner != 0)
        return unavailable("Input already active");
    self->target = GetWindowThreadProcessId(self->window, NULL);
    if (!th11_owns_window(self->process, self->window) || IsIconic(self->window) || !active ||
        !queue_allowed(owner, self->target, GetWindowThreadProcessId(active, NULL), active == self->window)) {
        return unavailable("TH11 requires an available, non-minimized window");
    }
    result = th11_keyboard_state(self, &polling);
    if (result.tag != TH11_OK)
        return result;
    self->lease = CreateMutexW(NULL, FALSE, L"Local\\auto_th11_keyboard");
    if (!self->lease || GetLastError() == ERROR_ALREADY_EXISTS) {
        th11_stop(self);
        return unavailable("Cannot acquire exclusive TH11 input");
    }
    /* Ensure the controller has a queue before attaching. */
    PeekMessageW(&msg, NULL, 0, 0, PM_NOREMOVE);
    if (!AttachThreadInput(owner, self->target, TRUE)) {
        DWORD error = GetLastError();
        th11_stop(self);
        return (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = error};
    }
    self->owner = owner;
    result = update_keyboard(self, 0);
    if (result.tag != TH11_OK) {
        th11_result rollback = th11_stop(self);
        if (rollback.tag == TH11_DETACH_FAILED)
            return rollback;
    }
    return result;
}

th11_result th11_set_input(th11_session *self, unsigned mask) {
    if (!self)
        return (th11_result){.tag = TH11_INVALID_SESSION};
    if (mask >= (1u << ARRAYSIZE(KEY_CODES)))
        return (th11_result){.tag = TH11_INVALID_ARGUMENT};
    if (self->owner != GetCurrentThreadId())
        return unavailable("TH11 input is not active on this thread");
    return update_keyboard(self, mask);
}
