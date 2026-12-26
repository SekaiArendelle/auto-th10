#include "snapshot.h"
#include <math.h>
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
    /* 0x432a90 sets state 4. 0x43122d checks timer < 8 before
     * accepting a rescue. Live stage 1 frames 1353 -> 1354 after X:
     * (state, timer, invulnerability) (4,0,6) -> (1,61,40), no life lost. */
    PLAYER_STATE = 0x928,
    STATE_TIMER = 0x948,
    INVULNERABILITY = 0x8bb4,
    /* 0x4311ac (normal) and 0x43124f (rescue). At frame 1362
     * the bomb was active (1); the normal-only blocker was clear. */
    BOMB_MANAGER = 0x4a8d64,
    BOMB_ACTIVE = 0x3c,
    DIALOGUE_MANAGER = 0x4a8d84,
    NORMAL_BLOCK = 0x4438,
    /* 0x41288a walks nodes (object, next). Matched stage 1 sprites and
     * excluded the invisible controller at (0,0), flags 0x1020. */
    ENEMIES = 0x4a8d7c,
    HEAD = 0x68,
    ENEMY_POS = 0x1070,
    ENEMY_SIZE = 0x110c,
    /* 0x411bc7 uses ENEMY_SIZE for damage from shots; 0x411df3..0x411e48
     * gates contact separately and halves the first contact diameter.
     * Live stage 1: 40x40 target with 16 diameter at frame 125; frame
     * 1362 had zero contact timers and null overrides on all nine nodes. */
    CONTACT_DIAMETER = 0x1114,
    CONTACT_TIMER = 0x25ac,
    FLAGS = 0x25bc,
    CONTACT_OVERRIDE = 0x2674,
    /* 0x408d07..0x408de3. Stage clock 1401: two 4x4 streams, slot 40
     * (144.6,283.5) moving (1.1,2.2); inactive slots retain old floats. */
    BULLETS = 0x4a8d68,
    FIRST_BULLET = 0x64,
    BULLET_COUNT = 2000,
    BULLET_SIZE = 0x910,
    /* First byte: removal at 0x408903, damage and shape at 0x408b9c.
     * Live frame 1362: fading 4x4 slots retained flags 3/7. The live
     * type table selects 0x409548 (circle bit) for type 17, radius 14. */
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
    /* List traversal at 0x41f810. Empty in stage 1; stage 3 frame 1303
     * linked two opposing beams directly through +8, then NULL. */
    LASERS = 0x4a8e94,
    LASER_HEAD = 0x18,
    LASER_NEXT = 0x08,
    /* Both live vtables point to update 0x425cc0. It extends the segment
     * from +3c/+40 along +54 using current length +58 (not cap +450)
     * and width +5c. Both started at (-76.9,114.66), length 7.875,
     * width 12, angles pi and zero, matching the opposing velocities. */
    LINE_VTABLE = 0x494a64,
    /* Stage 3 frame 9955: a downward 360-unit beam, width 2, phase 3.
     * Update 0x4272c0 uses the same segment fields. Phase at +0c cycles
     * through warning (3), widening (4), active (2) and fading (5).
     * Only 4 and 2 test collisions; keep 3 for advance warning. */
    TIMED_LINE_VTABLE = 0x494abc,
    TIMED_PHASE = 0x0c,
    TIMED_WARNING = 3,
    TIMED_FADING = 5,
    LINE_ORIGIN = 0x3c,
    LINE_ANGLE = 0x54,
    LINE_LENGTH = 0x58,
    LINE_WIDTH = 0x5c,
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

static bool valid_pair(const float pair[2], const char *field) {
    if (isfinite(pair[0]) && isfinite(pair[1]))
        return true;
    PyErr_Format(PyExc_RuntimeError, "Non-finite TH11 %s", field);
    return false;
}

static bool valid_size(const float size[2], const char *field) {
    if (!valid_pair(size, field))
        return false;
    if (size[0] >= 0 && size[1] >= 0)
        return true;
    PyErr_Format(PyExc_RuntimeError, "Negative TH11 %s", field);
    return false;
}

static bool enemies(HANDLE process, PyObject *list) {
    uint32_t manager, node;
    if (!object(process, ENEMIES, &manager) || !READ(manager + HEAD, node))
        return false;
    for (unsigned count = 0; node; ++count) {
        uint32_t links[2], flags, callback;
        int timer;
        float pos[2], size[2], diameter;
        unsigned char contact[CONTACT_OVERRIDE - CONTACT_TIMER + sizeof(uint32_t)];
        PyObject *row;
        if (count >= 4096) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 enemy list");
            return false;
        }
        if (!READ(node, links) || !READ(links[0] + CONTACT_TIMER, contact))
            return false;
        node = links[1];
        memcpy(&flags, contact + (FLAGS - CONTACT_TIMER), sizeof(flags));
        if (flags & 0x20)
            continue;
        if (!READ(links[0] + ENEMY_POS, pos) || !READ(links[0] + ENEMY_SIZE, size) ||
            !valid_pair(pos, "enemy position") || !valid_size(size, "enemy size"))
            return false;
        memcpy(&timer, contact, sizeof(timer));
        memcpy(&callback, contact + (CONTACT_OVERRIDE - CONTACT_TIMER), sizeof(callback));
        if ((flags & 0x400002) || timer > 0) {
            row = Py_BuildValue("(ffffO)", pos[0], pos[1], size[0], size[1], Py_None);
        }
        else if (callback) {
            /* Custom handlers bypass the circle. Retain the old target-box
             * approximation rather than silently declaring these harmless. */
            row = Py_BuildValue("(ffff)", pos[0], pos[1], size[0], size[1]);
        }
        else {
            if (!READ(links[0] + CONTACT_DIAMETER, diameter))
                return false;
            if (!isfinite(diameter) || diameter < 0) {
                PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 contact diameter");
                return false;
            }
            row = Py_BuildValue("(fffff)", pos[0], pos[1], size[0], size[1], diameter / 2);
        }
        if (!append(list, row))
            return false;
    }
    return true;
}

static bool projectile(PyObject *bullets, const unsigned char *slot) {
    uint16_t state;
    bool circular = (slot[0] & 0x10) != 0;
    float pos[2], velocity[2], size[2];
    memcpy(&state, slot + BULLET_STATE, sizeof(state));
    if (state != 1 || !(slot[0] & 2) || (slot[0] & 8))
        return true;
    memcpy(pos, slot + BULLET_POS, sizeof(pos));
    memcpy(velocity, slot + VELOCITY, sizeof(velocity));
    memcpy(size, slot + HITBOX, sizeof(size));
    /* 0x431e00 halves both extents; 0x431f70 takes the first as a radius. */
    if (circular)
        size[0] = size[1] = 2 * size[0];
    if (!valid_pair(pos, "bullet position") || !valid_pair(velocity, "bullet velocity") ||
        !valid_size(size, "bullet hitbox"))
        return false;
    return append(bullets, Py_BuildValue("(ffffffO)", pos[0], pos[1], size[0], size[1], velocity[0], velocity[1],
                                         circular ? Py_True : Py_False));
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
            if (!projectile(bullets, block + j * BULLET_SIZE))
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
            if (!valid_pair(pos, "item position") || !append(items, Py_BuildValue("(ffi)", pos[0], pos[1], kind)))
                return false;
        }
    }
    return true;
}

static bool lasers(HANDLE process, PyObject *list) {
    uint32_t manager, node;
    if (!object(process, LASERS, &manager) || !READ(manager + LASER_HEAD, node))
        return false;
    for (unsigned count = 0; node; ++count) {
        unsigned char data[LINE_WIDTH + sizeof(float)];
        uint32_t vtable;
        bool active = true;
        float pos[2], angle, length, width;
        if (count >= 4096) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 laser list");
            return false;
        }
        if (!READ(node, data))
            return false;
        memcpy(&vtable, data, sizeof(vtable));
        if (vtable != LINE_VTABLE && vtable != TIMED_LINE_VTABLE) {
            PyErr_Format(PyExc_RuntimeError, "Unsupported TH11 laser type: 0x%x", vtable);
            return false;
        }
        memcpy(&node, data + LASER_NEXT, sizeof(node));
        if (vtable == TIMED_LINE_VTABLE) {
            uint32_t phase;
            memcpy(&phase, data + TIMED_PHASE, sizeof(phase));
            active = phase != TIMED_WARNING;
            if (phase == TIMED_FADING)
                continue;
        }
        memcpy(pos, data + LINE_ORIGIN, sizeof(pos));
        memcpy(&angle, data + LINE_ANGLE, sizeof(angle));
        memcpy(&length, data + LINE_LENGTH, sizeof(length));
        memcpy(&width, data + LINE_WIDTH, sizeof(width));
        if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(angle) || !isfinite(length) || !isfinite(width) ||
            length < 0 || width < 0) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 line laser geometry");
            return false;
        }
        /* 0x4272c0 passes w - (16 + w)/3 for timed widths >= 32 to
         * 0x432070, which halves it. Project to the shared quarter-width
         * convention. Moving lines (0x425cc0) stay conservative as-is. */
        if (vtable == TIMED_LINE_VTABLE && width > 32) {
            width = 2 * (width - (16 + width) / 3);
            if (!isfinite(width)) {
                PyErr_SetString(PyExc_RuntimeError, "Invalid TH11 timed laser width");
                return false;
            }
        }
        /* Include growing beams and both tips conservatively, even before
         * the game's length threshold for collision checks. */
        if (!append(list, Py_BuildValue("(fffffO)", pos[0], pos[1], width, length, angle, active ? Py_True : Py_False)))
            return false;
    }
    return true;
}

PyObject *th11_snapshot(HANDLE process) {
    uint32_t player, score, bomb, dialogue;
    int state, timer, invulnerability, active, blocked;
    int power, maximum, unit, speeds[2];
    float pos[2];
    PyObject *targets, *bullets, *items, *beams, *result = NULL;
    if (!object(process, PLAYER, &player) || !READ(player + POSITION, pos) || !READ(player + SPEED, speeds) ||
        !READ(SCORE, score) || !READ(POWER, power) || !READ(MAX_POWER, maximum) || !READ(POWER_UNIT, unit))
        return NULL;
    if (!READ(player + PLAYER_STATE, state) || !READ(player + STATE_TIMER, timer) ||
        !READ(player + INVULNERABILITY, invulnerability) || !READ(BOMB_MANAGER, bomb) ||
        !READ(DIALOGUE_MANAGER, dialogue))
        return NULL;
    active = blocked = 1;
    if ((bomb && !READ(bomb + BOMB_ACTIVE, active)) || (dialogue && !READ(dialogue + NORMAL_BLOCK, blocked)))
        return NULL;
    if (!valid_pair(pos, "player position"))
        return NULL;
    targets = PyList_New(0);
    bullets = PyList_New(0);
    items = PyList_New(0);
    beams = PyList_New(0);
    if (targets && bullets && items && beams && lasers(process, beams) && enemies(process, targets) &&
        projectiles(process, bullets, items)) {
        result =
            Py_BuildValue("(Iiiiffii(iiiii)OOOO)", score, power, maximum, unit, pos[0], pos[1], speeds[0], speeds[1],
                          state, timer, invulnerability, active, blocked, targets, bullets, items, beams);
    }
    Py_XDECREF(beams);
    Py_XDECREF(items);
    Py_XDECREF(bullets);
    Py_XDECREF(targets);
    return result;
}
