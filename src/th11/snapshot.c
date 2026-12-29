#include "internal.h"
#include "../common/snapshot_array.h"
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
    /* TH11 1.00a final-clear writes at 0x41ebe0 and 0x41ed0a. Live stage 6
     * reached flags 0x236 (frame 37619) before the manager was unloaded. */
    DIALOGUE_FLAGS = 0x4420,
    DIALOGUE_GAME_CLEAR = 0x20,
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
    TIMED_FADING = 5,
    /* 0x4272c0, checked on Stage 4: counter resets to 1 at clocks
     * 10634/10654/10704 (180 warning, 20 widening, 50 active).
     * Next wave grew 8/frame to 460, widening to 16. Scripted rotation
     * changed +54 even with zero angular increment in the update. */
    TIMED_TIMER = 0x18,
    TIMED_GROWTH = 0x60,
    TIMED_CAP = 0x460,
    TIMED_WIDTH = 0x468,
    TIMED_WARNING = 0x470,
    TIMED_WIDENING = 0x474,
    TIMED_ACTIVE = 0x478,
    /* Static th11.exe 1.00a audit: 0x425df1..0x425e82 compares +58
     * with +450, extends by +60 * [0x4a7948], then on later ticks
     * translates +3c/+40 by +48/+4c * that same game-speed scalar.
     * Ghidra int-array indices 0x12/0x13 are byte offsets 0x48/0x4c. */
    GAME_SPEED = 0x4a7948,
    MOVING_VELOCITY = 0x48,
    MOVING_CAP = 0x450,
    /* 0x424830 initializes +18 to zero and +20 to GAME_SPEED. The
     * manager at 0x424ccf..0x424d1d advances +18 after virtual update.
     * Moving lines do not reset it on extension/translation transitions. */
    MOVING_AGE = 0x18,
    LINE_ORIGIN = 0x3c,
    LINE_ANGLE = 0x54,
    LINE_LENGTH = 0x58,
    LINE_WIDTH = 0x5c,
};

TH_DEFINE_APPEND(append_enemy, th11_enemy_array, th11_enemy)
TH_DEFINE_APPEND(append_bullet, th11_bullet_array, th11_bullet)
TH_DEFINE_APPEND(append_item, th11_item_array, th11_item)
TH_DEFINE_APPEND(append_laser, th11_laser_array, th11_laser)

void th11_snapshot_init(th11_snapshot *snapshot) {
    *snapshot = (th11_snapshot){0};
}

void th11_snapshot_clear(th11_snapshot *snapshot) {
    *snapshot = (th11_snapshot){
        .enemies = {.data = snapshot->enemies.data, .capacity = snapshot->enemies.capacity},
        .bullets = {.data = snapshot->bullets.data, .capacity = snapshot->bullets.capacity},
        .items = {.data = snapshot->items.data, .capacity = snapshot->items.capacity},
        .lasers = {.data = snapshot->lasers.data, .capacity = snapshot->lasers.capacity},
    };
}

void th11_snapshot_destroy(th11_snapshot *snapshot) {
    free(snapshot->enemies.data);
    free(snapshot->bullets.data);
    free(snapshot->items.data);
    free(snapshot->lasers.data);
    th11_snapshot_init(snapshot);
}

static bool fail(th11_result *failure, th11_result_tag tag) {
    *failure = (th11_result){.tag = tag};
    return false;
}

static bool invalid(th11_result *failure, const char *message) {
    *failure = (th11_result){.tag = TH11_INVALID_DATA, .value.message = message};
    return false;
}

#define READ(addr, var) th11_read_memory(session, (addr), &(var), sizeof(var), failure)

static bool object(const th11_session *session, uintptr_t address, uint32_t *value, th11_result *failure) {
    if (!READ(address, *value))
        return false;
    return *value || fail(failure, TH11_NOT_LOADED);
}

th11_result th11_keyboard_state(const th11_session *session, bool *polling) {
    uint32_t flags, active;
    th11_result result = {.tag = TH11_OK};
    th11_result *failure = &result;
    if (!READ(INPUT_FLAGS, flags) || !READ(KEYBOARD_ACTIVE, active))
        return result;
    if (flags & 0x400)
        return (th11_result){.tag = TH11_INPUT_UNAVAILABLE,
                             .value.message = "TH11 requires keyboard polling, not DirectInput"};
    *polling = active != 0;
    return result;
}

th11_result th11_read_status(const th11_session *session, th11_status *out) {
    uint32_t menu, player, dialogue, flags = 0;
    th11_status state = {0};
    th11_result result = {.tag = TH11_OK};
    th11_result *failure = &result;
    if (!session)
        return (th11_result){.tag = TH11_INVALID_SESSION};
    if (!out)
        return (th11_result){.tag = TH11_INVALID_ARGUMENT};
    if (!READ(STAGE_NUMBER, state.stage) || !READ(CLOCK_FRAME, state.clock) || !READ(LIVES, state.lives) ||
        !READ(PLAYER, player) || !READ(MENU, menu) || !READ(DIALOGUE_MANAGER, dialogue) ||
        (dialogue && !READ(dialogue + DIALOGUE_FLAGS, flags)))
        return result;
    /* Absent scene objects mean loading, not gameplay (menu 0). */
    state.loaded = player && menu;
    state.cleared = state.lives >= 0 && (flags & DIALOGUE_GAME_CLEAR) != 0;
    if (state.loaded && (!READ(menu + MENU_STATE, state.menu) || !READ(menu + CURSOR, state.cursor)))
        return result;
    *out = state;
    return result;
}

static bool valid_pair(const float pair[2], const char *message, th11_result *failure) {
    return (isfinite(pair[0]) && isfinite(pair[1])) || invalid(failure, message);
}

static bool valid_size(const float size[2], const char *message, th11_result *failure) {
    return (isfinite(size[0]) && isfinite(size[1]) && size[0] >= 0 && size[1] >= 0) || invalid(failure, message);
}

static bool enemies(const th11_session *session, th11_snapshot *out, th11_result *failure) {
    uint32_t manager, node;
    if (!object(session, ENEMIES, &manager, failure) || !READ(manager + HEAD, node))
        return false;
    for (unsigned count = 0; node; ++count) {
        uint32_t links[2], flags, callback;
        int timer;
        float pos[2], size[2], diameter;
        unsigned char contact[CONTACT_OVERRIDE - CONTACT_TIMER + sizeof(uint32_t)];
        th11_contact_kind kind;
        float radius = 0;
        if (count >= 4096) {
            return invalid(failure, "Invalid TH11 enemy list");
        }
        if (!READ(node, links) || !READ(links[0] + CONTACT_TIMER, contact))
            return false;
        node = links[1];
        memcpy(&flags, contact + (FLAGS - CONTACT_TIMER), sizeof(flags));
        if (flags & 0x20)
            continue;
        if (!READ(links[0] + ENEMY_POS, pos) || !READ(links[0] + ENEMY_SIZE, size) ||
            !valid_pair(pos, "Invalid TH11 enemy position", failure) ||
            !valid_size(size, "Invalid TH11 enemy size", failure))
            return false;
        memcpy(&timer, contact, sizeof(timer));
        memcpy(&callback, contact + (CONTACT_OVERRIDE - CONTACT_TIMER), sizeof(callback));
        if ((flags & 0x400002) || timer > 0) {
            kind = TH11_CONTACT_DISABLED;
        }
        else if (callback) {
            kind = TH11_CONTACT_CUSTOM;
        }
        else {
            if (!READ(links[0] + CONTACT_DIAMETER, diameter))
                return false;
            if (!isfinite(diameter) || diameter < 0) {
                return invalid(failure, "Invalid TH11 contact diameter");
            }
            kind = TH11_CONTACT_CIRCLE;
            radius = diameter / 2;
        }
        if (!append_enemy(&out->enemies, (th11_enemy){pos[0], pos[1], size[0], size[1], kind, radius, flags, timer}))
            return fail(failure, TH11_NO_MEMORY);
    }
    return true;
}

static bool projectile(th11_snapshot *out, const unsigned char *slot, th11_result *failure) {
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
    if (!valid_pair(pos, "Invalid TH11 bullet position", failure) ||
        !valid_pair(velocity, "Invalid TH11 bullet velocity", failure) ||
        !valid_size(size, "Invalid TH11 bullet hitbox", failure))
        return false;
    if (!append_bullet(&out->bullets,
                       (th11_bullet){pos[0], pos[1], size[0], size[1], velocity[0], velocity[1], circular, slot[0]}))
        return fail(failure, TH11_NO_MEMORY);
    return true;
}

/* Batch adjacent slots; a syscall per inactive projectile would dominate the frame. */
static bool projectiles(const th11_session *session, th11_snapshot *out, th11_result *failure) {
    unsigned char block[32 * BULLET_SIZE];
    uint32_t manager;
    if (!object(session, BULLETS, &manager, failure))
        return false;
    for (int start = 0; start < BULLET_COUNT; start += 32) {
        int n = min(32, BULLET_COUNT - start);
        if (!th11_read_memory(session, manager + FIRST_BULLET + start * BULLET_SIZE, block, n * BULLET_SIZE, failure))
            return false;
        for (int j = 0; j < n; ++j) {
            if (!projectile(out, block + j * BULLET_SIZE, failure))
                return false;
        }
    }
    if (!object(session, ITEMS, &manager, failure))
        return false;
    for (int start = 0; start < ITEM_COUNT; start += 32) {
        int n = min(32, ITEM_COUNT - start);
        if (!th11_read_memory(session, manager + FIRST_ITEM + start * ITEM_SIZE, block, n * ITEM_SIZE, failure))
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
            if (!valid_pair(pos, "Invalid TH11 item position", failure))
                return false;
            if (!append_item(&out->items, (th11_item){pos[0], pos[1], kind}))
                return fail(failure, TH11_NO_MEMORY);
        }
    }
    return true;
}

static bool timed_laser(const th11_session *session, const unsigned char *data, th11_laser *laser,
                        th11_result *failure) {
    unsigned char timing[TIMED_ACTIVE + sizeof(int32_t) - TIMED_CAP];
    if (!READ(laser->track + TIMED_CAP, timing))
        return false;
    memcpy(&laser->timer, data + TIMED_TIMER, sizeof(laser->timer));
    memcpy(&laser->growth, data + TIMED_GROWTH, sizeof(laser->growth));
    memcpy(&laser->max_length, timing, sizeof(laser->max_length));
    memcpy(&laser->target_width, timing + TIMED_WIDTH - TIMED_CAP, sizeof(laser->target_width));
    memcpy(&laser->warning, timing + TIMED_WARNING - TIMED_CAP, sizeof(laser->warning));
    memcpy(&laser->widening, timing + TIMED_WIDENING - TIMED_CAP, sizeof(laser->widening));
    memcpy(&laser->active, timing + TIMED_ACTIVE - TIMED_CAP, sizeof(laser->active));
    if (!isfinite(laser->growth) || !isfinite(laser->max_length) || !isfinite(laser->target_width))
        return invalid(failure, "Invalid TH11 timed laser geometry");
    return true;
}

static bool moving_laser(const th11_session *session, const unsigned char *data, th11_laser *laser,
                         th11_result *failure) {
    float velocity[2], speed;
    if (!READ(laser->track + MOVING_CAP, laser->max_length) || !READ(GAME_SPEED, speed))
        return false;
    memcpy(&laser->timer, data + MOVING_AGE, sizeof(laser->timer));
    memcpy(velocity, data + MOVING_VELOCITY, sizeof(velocity));
    memcpy(&laser->growth, data + TIMED_GROWTH, sizeof(laser->growth));
    laser->growth *= speed;
    laser->dx = velocity[0] * speed;
    laser->dy = velocity[1] * speed;
    if (!isfinite(speed) || speed < 0 || !isfinite(laser->growth) || !isfinite(laser->max_length) ||
        !isfinite(laser->dx) || !isfinite(laser->dy))
        return invalid(failure, "Invalid TH11 moving laser geometry");
    return true;
}

static bool lasers(const th11_session *session, th11_snapshot *out, th11_result *failure) {
    uint32_t manager, node;
    if (!object(session, LASERS, &manager, failure) || !READ(manager + LASER_HEAD, node))
        return false;
    for (unsigned count = 0; node; ++count) {
        unsigned char data[TIMED_GROWTH + sizeof(float)];
        th11_laser laser = {0};
        uint32_t address = node;
        uint32_t vtable;
        uint32_t phase = 0;
        float pos[2], angle, length, width;
        if (count >= 4096) {
            return invalid(failure, "Invalid TH11 laser list");
        }
        if (!READ(node, data))
            return false;
        memcpy(&vtable, data, sizeof(vtable));
        if (vtable != LINE_VTABLE && vtable != TIMED_LINE_VTABLE) {
            *failure = (th11_result){.tag = TH11_UNSUPPORTED_LASER, .value.laser_type = vtable};
            return false;
        }
        memcpy(&node, data + LASER_NEXT, sizeof(node));
        if (vtable == TIMED_LINE_VTABLE) {
            memcpy(&phase, data + TIMED_PHASE, sizeof(phase));
            if (phase == TIMED_FADING)
                continue;
            laser.track = address;
            if (!timed_laser(session, data, &laser, failure))
                return false;
        }
        if (vtable == LINE_VTABLE) {
            laser.track = address;
            if (!moving_laser(session, data, &laser, failure))
                return false;
        }
        memcpy(pos, data + LINE_ORIGIN, sizeof(pos));
        memcpy(&angle, data + LINE_ANGLE, sizeof(angle));
        memcpy(&length, data + LINE_LENGTH, sizeof(length));
        memcpy(&width, data + LINE_WIDTH, sizeof(width));
        if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(angle) || !isfinite(length) || !isfinite(width) ||
            length < 0 || width < 0) {
            return invalid(failure, "Invalid TH11 line laser geometry");
        }
        laser.x = pos[0];
        laser.y = pos[1];
        laser.angle = angle;
        laser.width = width;
        laser.length = length;
        laser.timed = vtable == TIMED_LINE_VTABLE;
        laser.phase = phase;
        if (!append_laser(&out->lasers, laser))
            return fail(failure, TH11_NO_MEMORY);
    }
    return true;
}

static bool read_player(const th11_session *session, th11_snapshot *out, th11_result *failure) {
    uint32_t player, score, bomb, dialogue;
    int state, timer, invulnerability, active, blocked;
    int power, maximum, unit, speeds[2];
    float pos[2];

    if (!object(session, PLAYER, &player, failure) || !READ(player + POSITION, pos) || !READ(player + SPEED, speeds) ||
        !READ(SCORE, score) || !READ(POWER, power) || !READ(MAX_POWER, maximum) || !READ(POWER_UNIT, unit))
        return false;
    if (!READ(player + PLAYER_STATE, state) || !READ(player + STATE_TIMER, timer) ||
        !READ(player + INVULNERABILITY, invulnerability) || !READ(BOMB_MANAGER, bomb) ||
        !READ(DIALOGUE_MANAGER, dialogue))
        return false;
    active = blocked = 1;
    if ((bomb && !READ(bomb + BOMB_ACTIVE, active)) || (dialogue && !READ(dialogue + NORMAL_BLOCK, blocked)))
        return false;
    if (!valid_pair(pos, "Invalid TH11 player position", failure))
        return false;
    out->score = score;
    out->power = power;
    out->max_power = maximum;
    out->power_unit = unit;
    out->x = pos[0];
    out->y = pos[1];
    out->speed = speeds[0];
    out->focus_speed = speeds[1];
    out->player_state = state;
    out->state_timer = timer;
    out->invulnerability = invulnerability;
    out->bomb_active = active;
    out->normal_block = blocked;
    return true;
}

th11_result th11_read_snapshot(const th11_session *session, th11_snapshot *out) {
    th11_result result = {.tag = TH11_OK};
    if (!out)
        return (th11_result){.tag = TH11_INVALID_ARGUMENT};
    th11_snapshot_clear(out);
    if (!session)
        return (th11_result){.tag = TH11_INVALID_SESSION};
    if (!read_player(session, out, &result) || !lasers(session, out, &result) || !enemies(session, out, &result) ||
        !projectiles(session, out, &result))
        th11_snapshot_clear(out);
    return result;
}
