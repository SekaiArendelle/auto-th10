#include "snapshot.h"
#include <stdint.h>
#include <string.h>

/* Original th11.exe 1.00a only. Compared the globals with the Easy stage 1
 * HUD, pause/resume and drops. Addresses are for the 32-bit game, not host
 * pointers. Game object pointers are borrowed for one sample only. */
enum {
    SCORE = 0x4a56e4,
    POWER = 0x4a56e8,
    LIVES = 0x4a5718,
    /* Ghidra: 0x4207ee increments this alongside the game-thread timer.
     * The adjacent 0x4a5738 also resets mid-stage (e.g. 0x41d339).
     * Live stage 1: this and the thread timer advanced 3345 -> 3359
     * while the adjacent counter went 0 -> 14; pause froze both. */
    CLOCK_FRAME = 0x4a5734,
    /* thprac STAGE_NUM; live 1.00a read 2 at frame 382 after the first
     * clear and 3 at frame 91 after the second. Not policy input. */
    STAGE_NUMBER = 0x4a5728,
    MAX_POWER = 0x4a5748,
    POWER_UNIT = 0x4a574c,
    /* 0x4576d3 branches away from GetKeyboardState on bit 10. Clear in the
     * live build where queue-local Down / Up changed the paused cursor. */
    INPUT_FLAGS = 0x4c3810,
    /* Ghidra: the stage poll checks this before reading the keyboard.
     * Live paused test: 0 -> 1 on WM_ACTIVATEAPP, then 0 after detach. */
    KEYBOARD_ACTIVE = 0x4c3d94,
    /* 0x42c9f2 cursor moved 0->1->0. +4 was 3 on pause, 0 while moving. */
    MENU = 0x4a8eb0,
    MENU_STATE = 4,
    CURSOR = 0x38,
    /* (0,400) -> (184,400) -> (-184,400). 0x4307c5 clamps fixed point
     * coordinates in 1/128 px. Speeds 576 / 256 matched right / focus-left. */
    PLAYER = 0x4a8eb4,
    POSITION = 0x87c,
    SPEED = 0x890,
    /* 0x41288a walks nodes (object, next). Matched stage 1 sprites and
     * excluded the invisible controller at (0,0), flags 0x1020. */
    ENEMIES = 0x4a8d7c,
    HEAD = 0x68,
    ENEMY_POS = 0x1070,
    ENEMY_SIZE = 0x110c,
    FLAGS = 0x25bc,
    /* 0x408d07..0x408de3. Stage clock 1401: two 4x4 streams, slot 40
     * (144.6,283.5) moving (1.1,2.2); inactive slots retain old floats. */
    BULLETS = 0x4a8d68,
    FIRST_BULLET = 0x64,
    BULLET_COUNT = 2000,
    BULLET_SIZE = 0x910,
    BULLET_STATE = 0x4b2,
    BULLET_POS = 0x43c,
    VELOCITY = 0x448,
    HITBOX = 0x45c,
    /* 0x4231ea and 0x423a75: kind, not sprite. Matched red P / blue point
     * at clock 920 and green stars at 1401. Offsets relative to first slot. */
    ITEMS = 0x4a8e90,
    FIRST_ITEM = 0x14,
    ITEM_COUNT = 2198,
    ITEM_SIZE = 0x478,
    ITEM_STATE = 0x464,
    ITEM_POS = 0x434,
    KIND = 0x468,
    /* List traversal at 0x41f810; confirmed empty during stage 1 streams.
     * Do not pretend nonempty, as yet uncalibrated lasers are safe. */
    LASERS = 0x4a8e94,
    LASER_HEAD = 0x18,
};

static bool sample(HANDLE process, uintptr_t address, void *out, size_t count) {
    if (!ReadProcessMemory(process, (const void *)address, out, count, NULL)) {
        DWORD error = GetLastError();
        PyErr_SetFromWindowsErr((int)error);
        return false;
    }
    return true;
}

#define READ(addr, var) sample(process, (addr), &(var), sizeof(var))

static bool object(HANDLE process, uintptr_t address, uint32_t *value) {
    if (!READ(address, *value))
        return false;
    if (*value)
        return true;
    PyErr_SetString(PyExc_ReferenceError, "TH11 is not in a loaded stage");
    return false;
}

bool th11_keyboard_state(HANDLE process, bool *polling) {
    uint32_t flags, active;
    if (!READ(INPUT_FLAGS, flags) || !READ(KEYBOARD_ACTIVE, active)) {
        return false;
    }
    if (flags & 0x400) {
        PyErr_SetString(PyExc_RuntimeError, "TH11 requires keyboard polling, not DirectInput");
        return false;
    }
    *polling = active != 0;
    return true;
}

PyObject *th11_status(HANDLE process) {
    uint32_t menu, player;
    int clock, state, cursor, lives, stage;
    if (!READ(STAGE_NUMBER, stage) || !READ(CLOCK_FRAME, clock) || !READ(LIVES, lives) || !READ(PLAYER, player) ||
        !READ(MENU, menu))
        return NULL;
    /* Scene objects may be absent between stages. Do not report this as
     * gameplay (menu 0), or hide an actual process read failure. */
    if (!player || !menu)
        return Py_BuildValue("(iOiii)", clock, Py_None, 0, lives, stage);
    if (!READ(menu + MENU_STATE, state) || !READ(menu + CURSOR, cursor))
        return NULL;
    return Py_BuildValue("(iiiii)", clock, state, cursor, lives, stage);
}

static bool append(PyObject *list, PyObject *row) {
    int result;
    if (!row)
        return false;
    result = PyList_Append(list, row);
    Py_DECREF(row);
    return result == 0;
}

static bool enemies(HANDLE process, PyObject *list) {
    uint32_t manager, node;
    if (!object(process, ENEMIES, &manager) || !READ(manager + HEAD, node))
        return false;
    for (unsigned count = 0; node; ++count) {
        uint32_t links[2], flags;
        float pos[2], size[2];
        if (count >= 4096) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 enemy list");
            return false;
        }
        if (!READ(node, links) || !READ(links[0] + FLAGS, flags))
            return false;
        node = links[1];
        if (flags & 0x20)
            continue;
        if (!READ(links[0] + ENEMY_POS, pos) || !READ(links[0] + ENEMY_SIZE, size) ||
            !append(list, Py_BuildValue("(ffff)", pos[0], pos[1], size[0], size[1])))
            return false;
    }
    return true;
}

/* Batch adjacent slots; a syscall per inactive projectile would dominate the frame. */
static bool projectiles(HANDLE process, PyObject *bullets, PyObject *items) {
    unsigned char block[32 * BULLET_SIZE];
    uint32_t manager;
    if (!object(process, BULLETS, &manager))
        return false;
    for (int start = 0; start < BULLET_COUNT; start += 32) {
        int n = min(32, BULLET_COUNT - start);
        if (!sample(process, manager + FIRST_BULLET + start * BULLET_SIZE, block, n * BULLET_SIZE))
            return false;
        for (int j = 0; j < n; ++j) {
            const unsigned char *slot = block + j * BULLET_SIZE;
            uint16_t state;
            float pos[2], velocity[2], size[2];
            memcpy(&state, slot + BULLET_STATE, sizeof(state));
            if (state != 1)
                continue;
            memcpy(pos, slot + BULLET_POS, sizeof(pos));
            memcpy(velocity, slot + VELOCITY, sizeof(velocity));
            memcpy(size, slot + HITBOX, sizeof(size));
            if (!append(bullets, Py_BuildValue("(ffffff)", pos[0], pos[1], size[0], size[1], velocity[0], velocity[1])))
                return false;
        }
    }
    if (!object(process, ITEMS, &manager))
        return false;
    for (int start = 0; start < ITEM_COUNT; start += 32) {
        int n = min(32, ITEM_COUNT - start);
        if (!sample(process, manager + FIRST_ITEM + start * ITEM_SIZE, block, n * ITEM_SIZE))
            return false;
        for (int j = 0; j < n; ++j) {
            const unsigned char *slot = block + j * ITEM_SIZE;
            int state, kind;
            float pos[2];
            memcpy(&state, slot + ITEM_STATE, sizeof(state));
            if (!state)
                continue;
            memcpy(pos, slot + ITEM_POS, sizeof(pos));
            memcpy(&kind, slot + KIND, sizeof(kind));
            if (!append(items, Py_BuildValue("(ffi)", pos[0], pos[1], kind)))
                return false;
        }
    }
    return true;
}

PyObject *th11_snapshot(HANDLE process) {
    uint32_t player, manager, laser, score;
    int power, maximum, unit, speeds[2];
    float pos[2];
    PyObject *targets, *bullets, *items, *result = NULL;
    if (!object(process, PLAYER, &player) || !READ(player + POSITION, pos) || !READ(player + SPEED, speeds) ||
        !READ(SCORE, score) || !READ(POWER, power) || !READ(MAX_POWER, maximum) || !READ(POWER_UNIT, unit) ||
        !object(process, LASERS, &manager) || !READ(manager + LASER_HEAD, laser))
        return NULL;
    if (laser)
        return PyErr_Format(PyExc_RuntimeError, "TH11 laser geometry not yet supported");
    targets = PyList_New(0);
    bullets = PyList_New(0);
    items = PyList_New(0);
    if (targets && bullets && items && enemies(process, targets) && projectiles(process, bullets, items)) {
        result = Py_BuildValue("(IiiiffiiOOO)", score, power, maximum, unit, pos[0], pos[1], speeds[0], speeds[1],
                               targets, bullets, items);
    }
    Py_XDECREF(items);
    Py_XDECREF(bullets);
    Py_XDECREF(targets);
    return result;
}
