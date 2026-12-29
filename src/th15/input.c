#include "internal.h"

/* TH15's DirectInput path (0x402aa0, flags 0x4603 in the tested game)
 * needs scan codes. Arrows use the extended, not numeric keypad, codes. */
static const WORD scans[] = {0x4b, 0x4d, 0x48, 0x50, 0x2c, 0x2a, 0x2d, 0x01};

static th15_result unavailable(const char *message) {
    return (th15_result){.tag = TH15_INPUT_UNAVAILABLE, .value.message = message};
}

static bool foreground(const th15_session *session) {
    return th15_owns_window(session->process, session->window) && !IsIconic(session->window) &&
           GetForegroundWindow() == session->window;
}

static th15_result reserve(th15_session *session) {
    if (session->lease)
        return unavailable("TH15 input already active");
    session->lease = CreateMutexW(NULL, FALSE, L"Local\\auto_th15_keyboard");
    if (!session->lease)
        return (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = GetLastError()};
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(session->lease);
        session->lease = NULL;
        return unavailable("TH15 input already reserved");
    }
    return (th15_result){.tag = TH15_OK};
}

th15_result th15_start(th15_session *session) {
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    if (!foreground(session))
        return unavailable("TH15 must be foreground");
    return reserve(session);
}

/* 0x402aa0 and the action polling callers select GetKeyboardState
 * when bit 0x400 is clear. Observed 0x4603 on the verified game;
 * clearing just this bit let the attached queue resume a paused stage. */
enum {
    INPUT_FLAGS = 0x4e7f08,
    DIRECTINPUT = 0x400,
    ACTIVE_APP = 0x519bc0,
};

static const BYTE keys[] = {VK_LEFT, VK_RIGHT, VK_UP, VK_DOWN, 'Z', VK_SHIFT, 'X', VK_ESCAPE};

static th15_result win32_error(DWORD error) {
    return (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = error};
}

static bool polling_window(const th15_session *session, DWORD owner, DWORD target) {
    HWND foreground_window = GetForegroundWindow();
    DWORD thread = foreground_window ? GetWindowThreadProcessId(foreground_window, NULL) : 0;
    return owner && target && owner != target && thread != owner &&
           (thread != target || foreground_window == session->window) &&
           th15_owns_window(session->process, session->window) && IsWindowVisible(session->window) &&
           !IsIconic(session->window) && GetWindowThreadProcessId(session->window, NULL) == target;
}

static bool notify_polling(HWND window, bool active) {
    return SendMessageTimeoutW(window, WM_ACTIVATEAPP, active, 0, SMTO_ABORTIFHUNG | SMTO_BLOCK, 250, NULL) != 0;
}

static th15_result set_polling_mode(th15_session *session, bool directinput) {
    th15_result failure;
    uint32_t flags;
    if (!th15_read_memory(session, INPUT_FLAGS, &flags, sizeof(flags), &failure))
        return failure;
    flags = (flags & ~DIRECTINPUT) | (directinput ? DIRECTINPUT : 0);
    if (!WriteProcessMemory(session->polling_writer, (void *)INPUT_FLAGS, &flags, sizeof(flags), NULL))
        return win32_error(GetLastError());
    return (th15_result){.tag = TH15_OK};
}

static bool write_poll_keys(unsigned mask) {
    BYTE state[256];
    if (!GetKeyboardState(state))
        return false;
    for (unsigned j = 0; j < ARRAYSIZE(keys); ++j) {
        BYTE key = keys[j];
        state[key] = (BYTE)((state[key] & 0x7f) | ((mask & (1u << j)) ? 0x80 : 0));
    }
    return SetKeyboardState(state) != 0;
}

static th15_result poll_input(th15_session *session, unsigned mask) {
    th15_result failure;
    uint32_t active, flags;
    ULONGLONG deadline;
    if (session->polling_stopping || session->polling_owner != GetCurrentThreadId() ||
        !polling_window(session, session->polling_owner, session->polling_target))
        return unavailable("TH15 keyboard queue unavailable");
    if (!th15_read_memory(session, INPUT_FLAGS, &flags, sizeof(flags), &failure) ||
        !th15_read_memory(session, ACTIVE_APP, &active, sizeof(active), &failure))
        return failure;
    if (flags & DIRECTINPUT)
        return unavailable("TH15 changed its keyboard mode");
    if (!active) {
        session->polling_activated = true;
        /* A synchronous send can block on an attached input queue. */
        if (!SendNotifyMessageW(session->window, WM_ACTIVATEAPP, TRUE, 0))
            return unavailable("TH15 keyboard activation failed");
        deadline = GetTickCount64() + 250;
        do {
            if (GetTickCount64() >= deadline)
                return unavailable("TH15 did not acknowledge keyboard activation");
            Sleep(2);
            if (!th15_read_memory(session, ACTIVE_APP, &active, sizeof(active), &failure))
                return failure;
        } while (!active);
    }
    if (!polling_window(session, session->polling_owner, session->polling_target))
        return unavailable("TH15 keyboard queue changed");
    if (!write_poll_keys(mask))
        return win32_error(GetLastError());
    return (th15_result){.tag = TH15_OK};
}

th15_result th15_start_background(th15_session *session) {
    MSG msg;
    th15_result result;
    uint32_t flags;
    DWORD owner, target;
    th15_result rollback;
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    owner = GetCurrentThreadId();
    target = GetWindowThreadProcessId(session->window, NULL);
    if (!polling_window(session, owner, target))
        return unavailable("TH15 requires an available, non-minimized keyboard queue");
    result = reserve(session);
    if (result.tag != TH15_OK)
        return result;
    session->background = true;
    if (!th15_read_memory(session, INPUT_FLAGS, &flags, sizeof(flags), &result))
        goto failed;
    if (flags & DIRECTINPUT) {
        /* Read-only sessions do not ask for write access. This opt-in writes
         * only the input selector; no patch, remote code or disk config. */
        session->polling_writer =
            OpenProcess(PROCESS_VM_OPERATION | PROCESS_VM_WRITE, FALSE, GetProcessId(session->process));
        if (!session->polling_writer) {
            result = win32_error(GetLastError());
            goto failed;
        }
    }
    PeekMessageW(&msg, NULL, 0, 0, PM_NOREMOVE);
    if (!AttachThreadInput(owner, target, TRUE)) {
        result = win32_error(GetLastError());
        goto failed;
    }
    session->polling_owner = owner;
    session->polling_target = target;
    if (flags & DIRECTINPUT) {
        result = set_polling_mode(session, false);
        if (result.tag != TH15_OK)
            goto failed;
        session->restore_directinput = true;
    }
    result = poll_input(session, 0);
    if (result.tag == TH15_OK)
        return result;
failed:
    rollback = th15_stop(session);
    return rollback.tag == TH15_OK ? result : rollback;
}

static th15_result stop_polling(th15_session *session) {
    th15_result detach = {.tag = TH15_OK};
    bool alive = WaitForSingleObject(session->process, 0) != WAIT_OBJECT_0;
    if (session->polling_owner && session->polling_owner != GetCurrentThreadId())
        return unavailable("Stop TH15 background input on the starting thread");
    session->polling_stopping = true;
    if (session->polling_owner) {
        if (polling_window(session, session->polling_owner, session->polling_target))
            write_poll_keys(0);
        /* Detachment resets the keyboard state, including after a focus
         * change. Do not leave any synthetic key state in a shared queue. */
        if (!AttachThreadInput(session->polling_owner, session->polling_target, FALSE)) {
            DWORD error = GetLastError();
            if (alive && th15_owns_window(session->process, session->window))
                detach = win32_error(error);
        }
        if (detach.tag == TH15_OK)
            session->polling_owner = 0;
    }
    if (session->restore_directinput && alive) {
        th15_result result = set_polling_mode(session, true);
        if (result.tag != TH15_OK)
            return result;
    }
    session->restore_directinput = false;
    if (detach.tag != TH15_OK)
        return detach;
    if (session->polling_activated && alive && th15_owns_window(session->process, session->window) &&
        !foreground(session)) {
        if (!notify_polling(session->window, false))
            return unavailable("Failed to restore TH15 activation");
        if (foreground(session) && !notify_polling(session->window, true))
            return unavailable("Failed to restore TH15 activation");
    }
    session->polling_activated = false;
    if (session->polling_writer) {
        CloseHandle(session->polling_writer);
        session->polling_writer = NULL;
    }
    return (th15_result){.tag = TH15_OK};
}

/* Record each accepted transition even if a later one fails, so cleanup
 * can release exactly the keys still owned by this session. */
static th15_result apply(th15_session *session, unsigned mask) {
    th15_result result = {.tag = TH15_OK};
    for (unsigned j = 0; j < ARRAYSIZE(scans); ++j) {
        const unsigned bit = 1u << j;
        const bool press = (mask & bit) != 0;
        INPUT input = {.type = INPUT_KEYBOARD};
        if (!((session->held ^ mask) & bit))
            continue;
        input.ki.wScan = scans[j];
        input.ki.dwFlags = KEYEVENTF_SCANCODE | (j < 4 ? KEYEVENTF_EXTENDEDKEY : 0) | (press ? 0 : KEYEVENTF_KEYUP);
        if (press && !foreground(session))
            return unavailable("TH15 lost foreground");
        if (SendInput(1, &input, sizeof(input)) == 1) {
            session->held ^= bit;
        }
        else {
            result = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = GetLastError()};
            if (mask)
                break;
        }
    }
    return result;
}

th15_result th15_set_input(th15_session *session, unsigned mask) {
    th15_result result;
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    if (!session->lease)
        return unavailable("TH15 input not started");
    if (session->background) {
        if (mask >= (1u << ARRAYSIZE(scans)))
            result = (th15_result){.tag = TH15_INVALID_ARGUMENT};
        else
            result = poll_input(session, mask);
        if (result.tag != TH15_OK) {
            th15_result cleanup = th15_stop(session);
            if (cleanup.tag != TH15_OK)
                return cleanup;
        }
        return result;
    }
    if (mask >= (1u << ARRAYSIZE(scans)))
        result = (th15_result){.tag = TH15_INVALID_ARGUMENT};
    else if (mask && !foreground(session))
        result = unavailable("TH15 lost foreground");
    else
        result = apply(session, mask);
    if (result.tag != TH15_OK && mask)
        apply(session, 0);
    return result;
}

th15_result th15_stop(th15_session *session) {
    th15_result result;
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    if (session->background)
        result = stop_polling(session);
    else
        result = apply(session, 0);
    if (session->lease && result.tag == TH15_OK) {
        CloseHandle(session->lease);
        session->lease = NULL;
        session->background = false;
        session->polling_stopping = false;
    }
    return result;
}
