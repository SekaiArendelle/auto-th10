#ifndef AUTO_TH11_KEYBOARD_H
#define AUTO_TH11_KEYBOARD_H

#include <stdbool.h>
#include <windows.h>

static const BYTE KEY_CODES[] = {VK_LEFT, VK_RIGHT, VK_UP, VK_DOWN, 'Z', VK_SHIFT, 'X', VK_ESCAPE};

/* The game itself can be foreground, but not a same-thread dialog or
 * the controller's own GUI. A transient NULL foreground during Alt+Tab
 * does not change which two threads are attached. */
static inline bool queue_allowed(DWORD owner, DWORD target, DWORD foreground, bool game_window) {
    return owner && target && owner != target && foreground != owner && (foreground != target || game_window);
}

static inline bool game_is_foreground(DWORD target) {
    HWND active = GetForegroundWindow();
    return active && GetWindowThreadProcessId(active, NULL) == target;
}

/* Overlay only the action keys' down bits. In particular, preserve Alt,
 * Tab, lock-key toggles and other input unrelated to gameplay. */
static inline void apply_action(BYTE keys[256], unsigned mask) {
    for (unsigned j = 0; j < ARRAYSIZE(KEY_CODES); ++j) {
        BYTE key = KEY_CODES[j];
        keys[key] = (BYTE)((keys[key] & 0x7f) | ((mask & (1u << j)) ? 0x80 : 0));
    }
}

#endif
