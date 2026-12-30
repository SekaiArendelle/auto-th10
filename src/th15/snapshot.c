#include "internal.h"
#include "../common/snapshot_array.h"
#include <math.h>
#include <string.h>

/* TH15 1.00b Easy Pointdevice, Stage 1. The stage update increments
 * 0x4e73fc (43 -> 253 over 210 frames, frozen in pause). Chapter index
 * is saved by the chapter replay writer. Difficulty 0 matches Easy.
 * HUD score 3980 matched 398 tens, power 1.02 matched 102/400. The
 * life counter still reads 2 beside DISABLE; mode bits were 0x100. */
enum {
    STAGE = 0x4e73f0,
    CHAPTER = 0x4e73f8,
    CLOCK = 0x4e73fc,
    SCORE = 0x4e740c,
    DIFFICULTY = 0x4e7410,
    POWER = 0x4e7440,
    MAX_POWER = 0x4e7444,
    LIVES = 0x4e7450,
    BOMBS = 0x4e745c,
    MODE = 0x4e7794,
    /* 0x44fc60 switches menu 1 -> 0 -> 1 on resume/pause; page 6
     * interactive, Down/Up moved cursor 0 -> 1 -> 0 on frozen frame 43. */
    MENU = 0x4e9bb4,
    CURSOR = 0x34,
    MENU_KIND = 0x1ec,
    PAGE = 0x1f4,
    /* 0x455d00 reads centre and base hit parameter. Observed (0,400)
     * -> (184,400) -> (-6,400) and base 2.0 on the same player. */
    PLAYER = 0x4e9bb8,
    POSITION = 0x618,
    /* 0x454a70 dispatches by state and tests age < 8 before rescue.
     * Stage 4 chapter 4, clocks 5283..5291: state 4, age 0..8,
     * immunity 6..0 (checked separately at collision); then state 2. */
    PLAYER_STATE = 0x16220,
    STATE_AGE = 0x630,
    INVULNERABILITY = 0x16284,
    /* 0x414a80 checks these before 0x414900 consumes stock. Live
     * Stage 4: inactive, HUD gate 0, enemy count 4 on the hit frame;
     * X at 5283 -> active 1, stock 7 -> 6 and immunity 40 at 5284. */
    BOMB_MANAGER = 0x4e9a68,
    BOMB_ACTIVE = 0x24,
    HUD = 0x4e9a8c,
    HUD_BLOCKED = 0x1b8,
    ENEMY_COUNT = 0x18c,
    PARAMETERS = 0x2c008,
    RADIUS = 4,
    /* 0x4254d0 list and 0x415d90 targeting filter. Frame 253: node
     * embedded at +14f4, fairy (94,197) matched screen (318,213);
     * control object had flag 0x20. */
    ENEMIES = 0x4e9a80,
    ENEMY_HEAD = 0x180,
    ENEMY_LINK = 0x14f4,
    ENEMY_POS = 0x1250,
    ENEMY_FLAGS = 0x526c,
    /* 0x427a10 has a separate contact test. 0x427efa loads +0x118
     * from the embedded state (+0x120c), then multiplies by 0.5;
     * the oriented-box call at 0x427ffe takes both full extents.
     * Easy frame 981: 16 standard circles, dimensions 16x16, no
     * countdown/callback; the control object had flag 0x20. */
    CONTACT_SIZE = 0x1324,
    CONTACT_DELAY = 0x521c,
    CONTACT_CALLBACK = 0x5730,
    /* 0x418c60/0x41a600: verified all 2000 slots on the free list
     * before spawn. Active links at +10 point back to their slots.
     * 0x419390/0x419a50: frame 733 -> 814, state 2 -> 1, timer 82,
     * (-41.91,131.52) -> (-26.99,243.02), velocity (0.199,1.487),
     * flags 0x13, native size (4,4), scale 1. 0x419a50 dispatches
     * by shape, not sprite: 0x10 selects circle (0x455d00), else
     * axis-aligned box (0x455be0); 0x40 scales either shape (0x419ae6
     * loads scale and multiplies the circle radius in XMM2). */
    BULLETS = 0x4e9a6c,
    BULLET_HEAD = 0x6c,
    BULLET_LINK = 0x10,
    BULLET_FLAGS = 0x20,
    BULLET_POS = 0xc38,
    VELOCITY = 0xc44,
    SIZE_X = 0xc58,
    STATE = 0xc8a,
    SCALE = 0x1438,
    TIMER = 0x146c,
    /* 0x4417e0 walks objects at manager +0x14, next +8.
     * 0x4419d0 constructs line, infinite, curve and beam (cases 0..3).
     * Live vtable slots +0x34: 0x443640, 0x445b50, 0x4486c0 and
     * 0x441090 respectively. Beam has no hit test or update (0x44b7d0).
     * The manager and empty head were read in the running 1.00b build. */
    LASERS = 0x4e9ba0,
    LASER_HEAD = 0x14,
    LASER_LINE_VTABLE = 0x4cc964,
    LASER_INFINITE_VTABLE = 0x4cc8f8,
    LASER_BEAM_VTABLE = 0x4cc88c,
    LASER_CURVE_VTABLE = 0x4cc820,
    LASER_POS = 0x54,
    /* 0x4430e0 increments age and grows length by rate * game speed
     * until the target, then translates. Stage 5 ch. 65, clock 20008:
     * ages 47/38, lengths 282/228, rate 6, speed 1, target 300.
     * Simultaneous lines reused IDs 0 and 1, not their list slots. */
    LASER_VELOCITY = 0x60, /* 0x4430e0 uses +0x60/+0x64 after extension. */
    LASER_AGE = 0x44,
    LASER_RATE = 0x78,
    LASER_TARGET = 0x5e4,
    GAME_SPEED = 0x4e73e8,
    LASER_LINE_FLAGS = 0x608,
    /* Static binary verification, TH15 1.00b SHA256 67a64235...910364:
     * 0x4459d6..0x445a92 compares +1c with +604/+608/+60c/+610,
     * resets the timer at each transition, and widens from +5fc using
     * float timer +20. Manager 0x441873..0x4418ca advances both clocks
     * AFTER collision. Evidence: audit-th15/{targeted,followup}.txt and
     * impl-th15-infinite/clocks.txt (0x409040 reset); NOT live verified. */
    LASER_PHASE_TIMER = 0x1c,
    LASER_PHASE_TIME = 0x20,
    LASER_FULL_WIDTH = 0x5fc,
    LASER_WARNING = 0x604,
    LASER_RAMP = 0x608,
    LASER_ACTIVE = 0x60c,
    LASER_FADE = 0x610,
    LASER_CURVE_COUNT = 0x5f4,
    LASER_CURVE_POINTS = 0x153c,
    /* 0x421230 initializes 600 ordinary + 4096 special slots. 0x43f830
     * processes both arrays as one pool. On Easy frame 981, slots 589–596
     * were state 1, kind 2, at the positions of the eight point drops. */
    ITEMS = 0x4e9a9c,
    ITEM_FIRST = 0x10,
    ITEM_STRIDE = 0xc88,
    ITEM_COUNT = 600 + 4096,
    ITEM_POS = 0xc20,
    ITEM_STATE = 0xc64,
    ITEM_KIND = 0xc68,
    ITEM_BATCH = 32,
};

#define READ(address, value) th15_read_memory(session, (address), &(value), sizeof(value), &failure)

static th15_result invalid(const char *message) {
    return (th15_result){.tag = TH15_INVALID_DATA, .value.message = message};
}

th15_result th15_read_status(const th15_session *session, th15_status *out) {
    th15_result failure;
    th15_status state = {0};
    uint32_t menu, player;
    if (!out)
        return (th15_result){.tag = TH15_INVALID_ARGUMENT};
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    if (!READ(MENU, menu) || !READ(PLAYER, player) || !READ(STAGE, state.stage) || !READ(CLOCK, state.clock) ||
        !READ(CHAPTER, state.chapter) || !READ(DIFFICULTY, state.difficulty) || !READ(MODE, state.mode))
        return failure;
    state.mode &= 0x300;
    state.loaded = menu && player;
    if (state.loaded &&
        (!READ(menu + MENU_KIND, state.menu) || !READ(menu + PAGE, state.page) || !READ(menu + CURSOR, state.cursor)))
        return failure;
    *out = state;
    return (th15_result){.tag = TH15_OK};
}

void th15_snapshot_init(th15_snapshot *snapshot) {
    if (snapshot)
        *snapshot = (th15_snapshot){0};
}

void th15_snapshot_clear(th15_snapshot *snapshot) {
    if (!snapshot)
        return;
    *snapshot = (th15_snapshot){
        .enemies = {.data = snapshot->enemies.data, .capacity = snapshot->enemies.capacity},
        .contacts = {.data = snapshot->contacts.data, .capacity = snapshot->contacts.capacity},
        .bullets = {.data = snapshot->bullets.data, .capacity = snapshot->bullets.capacity},
        .lasers = {.data = snapshot->lasers.data, .capacity = snapshot->lasers.capacity},
        .items = {.data = snapshot->items.data, .capacity = snapshot->items.capacity},
    };
}

void th15_snapshot_destroy(th15_snapshot *snapshot) {
    if (!snapshot)
        return;
    free(snapshot->enemies.data);
    free(snapshot->contacts.data);
    free(snapshot->bullets.data);
    free(snapshot->lasers.data);
    free(snapshot->items.data);
    th15_snapshot_init(snapshot);
}

TH_DEFINE_APPEND(append_enemy, th15_enemy_array, th15_enemy)
TH_DEFINE_APPEND(append_contact, th15_contact_array, th15_contact)
TH_DEFINE_APPEND(append_bullet, th15_bullet_array, th15_bullet)
TH_DEFINE_APPEND(append_laser, th15_laser_array, th15_laser)
TH_DEFINE_APPEND(append_item, th15_item_array, th15_item)

static th15_result enemies(const th15_session *session, uint32_t manager, th15_snapshot *out) {
    th15_result failure;
    uint32_t node;
    if (!READ(manager + ENEMY_HEAD, node))
        return failure;
    /* Defensive traversal budget, not a measured enemy capacity. */
    for (unsigned count = 0; node; ++count) {
        uint32_t link[2];
        float pos[2];
        uint32_t flags;
        bool aim, contact;
        int32_t delay;
        if (count >= 4096)
            return invalid("Unbounded enemy list");
        if (!READ(node, link))
            return failure;
        if (node <= ENEMY_LINK || link[0] != node - ENEMY_LINK || link[1] == node)
            return invalid("Invalid enemy link");
        node = link[1];
        if (!READ(link[0] + ENEMY_FLAGS, flags))
            return failure;
        aim = !(flags & 0x0c000021);
        /* The manager discards pending removals (0x02000000) before update. */
        contact = !(flags & 0x06000022);
        if (contact) {
            if (!READ(link[0] + CONTACT_DELAY, delay))
                return failure;
            contact = delay <= 0;
        }
        if (!aim && !contact)
            continue;
        if (!READ(link[0] + ENEMY_POS, pos))
            return failure;
        if (!isfinite(pos[0]) || !isfinite(pos[1]))
            return invalid("Invalid enemy position");
        if (aim && !append_enemy(&out->enemies, (th15_enemy){.x = pos[0], .y = pos[1], .flags = flags}))
            return (th15_result){.tag = TH15_NO_MEMORY};
        if (contact) {
            uint32_t callback;
            float size[2];
            th15_contact entry = {.x = pos[0], .y = pos[1], .shape = TH15_CONTACT_CUSTOM};
            if (!READ(link[0] + CONTACT_CALLBACK, callback))
                return failure;
            if (!callback) {
                if (!READ(link[0] + CONTACT_SIZE, size))
                    return failure;
                if (!isfinite(size[0]) || !isfinite(size[1]) || size[0] < 0 || size[1] < 0)
                    return invalid("Invalid enemy contact size");
                entry.size_x = size[0];
                entry.size_y = size[1];
                entry.shape = flags & 0x1000 ? TH15_CONTACT_ORIENTED_BOX : TH15_CONTACT_CIRCLE;
            }
            if (!append_contact(&out->contacts, entry))
                return (th15_result){.tag = TH15_NO_MEMORY};
        }
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result bullets(const th15_session *session, uint32_t manager, th15_bullet_array *out) {
    th15_result failure;
    uint32_t node;
    if (!READ(manager + BULLET_HEAD, node))
        return failure;
    for (unsigned count = 0; node; ++count) {
        uint32_t link[5];
        unsigned char geometry[STATE + 2 - BULLET_POS], timing[TIMER + 4 - SCALE];
        uint16_t state;
        float scale = 1.0f;
        th15_bullet bullet;
        if (count >= 2000)
            return invalid("Unbounded bullet list");
        if (!READ(node, link))
            return failure;
        if (node <= BULLET_LINK || link[0] != node - BULLET_LINK || link[1] == node)
            return invalid("Invalid bullet link");
        node = link[1];
        bullet.flags = link[(BULLET_FLAGS - BULLET_LINK) / 4];
        if (!(bullet.flags & 2))
            continue;
        if (!READ(link[0] + BULLET_POS, geometry))
            return failure;
        memcpy(&state, geometry + (STATE - BULLET_POS), sizeof(state));
        if (state != 1 && state != 2)
            continue;
        if (!READ(link[0] + SCALE, timing))
            return failure;
        bullet.state = state;
        memcpy(&bullet.timer, timing + (TIMER - SCALE), sizeof(int));
        /* 0x419390 suppresses the moving test under 0x200 and tests
         * spawning bullets from age 8. 0x41a0xx uses graze-only mode
         * for flag 0x100. This does not describe the player's immunity. */
        bullet.hit_test_enabled = !(bullet.flags & 0x108) && (state == 1 ? !(bullet.flags & 0x200) : bullet.timer >= 8);
        memcpy(&bullet.x, geometry, sizeof(float));
        memcpy(&bullet.y, geometry + 4, sizeof(float));
        memcpy(&bullet.dx, geometry + (VELOCITY - BULLET_POS), sizeof(float));
        memcpy(&bullet.dy, geometry + (VELOCITY - BULLET_POS) + 4, sizeof(float));
        memcpy(&bullet.size_x, geometry + (SIZE_X - BULLET_POS), sizeof(float));
        memcpy(&bullet.size_y, geometry + (SIZE_X - BULLET_POS) + 4, sizeof(float));
        if (bullet.flags & 0x40)
            memcpy(&scale, timing, sizeof(float));
        bullet.size_x *= scale;
        bullet.size_y *= scale;
        if (!isfinite(bullet.x) || !isfinite(bullet.y) || !isfinite(bullet.dx) || !isfinite(bullet.dy) ||
            !isfinite(bullet.size_x) || !isfinite(bullet.size_y) || bullet.size_x < 0 || bullet.size_y < 0)
            return invalid("Invalid bullet geometry");
        if (!append_bullet(out, bullet))
            return (th15_result){.tag = TH15_NO_MEMORY};
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result curve_laser(const th15_session *session, uint32_t node, th15_laser laser, th15_laser_array *out) {
    th15_result failure;
    uint32_t count, points;
    float total = 0;
    if (!READ(node + LASER_CURVE_COUNT, count) || !READ(node + LASER_CURVE_POINTS, points))
        return failure;
    /* This is an adapter safety budget, not an engine limit. 0x447aa0
     * allocates count records; 0x4486c0 tests all but the last one. */
    if (count > 4096 || (count > 1 && !points))
        return invalid("Invalid curve laser buffer");
    laser.width *= 0.5f;
    for (uint32_t i = 1; i < count; ++i) {
        float point[8];
        float shift;
        if (!READ((uintptr_t)points + (i - 1) * sizeof(point), point))
            return failure;
        if (!isfinite(point[0]) || !isfinite(point[1]) || !isfinite(point[6]) || !isfinite(point[7]) || point[7] < 0)
            return invalid("Invalid curve laser geometry");
        laser.length = point[7];
        total += laser.length;
        if (total < 16 || laser.length == 0)
            continue;
        /* 0x448784 starts the collision rectangle half a segment forward. */
        laser.angle = point[6];
        shift = laser.length * 0.5f;
        laser.x = point[0] + cosf(laser.angle) * shift;
        laser.y = point[1] + sinf(laser.angle) * shift;
        if (!isfinite(laser.x) || !isfinite(laser.y))
            return invalid("Invalid curve laser origin");
        if (!append_laser(out, laser))
            return (th15_result){.tag = TH15_NO_MEMORY};
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result lasers(const th15_session *session, uint32_t manager, th15_laser_array *out) {
    th15_result failure;
    uint32_t node, previous = manager + 0xc;
    float speed = 0;
    bool have_speed = false;
    if (!READ(manager + LASER_HEAD, node))
        return failure;
    for (unsigned count = 0; node; ++count) {
        uint32_t header[0x84 / 4];
        float geometry[9];
        uint32_t object = node;
        th15_laser laser = {0};
        if (count >= 512)
            return invalid("Unbounded laser list");
        if (!READ(node, header))
            return failure;
        if (header[1] != previous || header[2] == node)
            return invalid("Invalid laser link");
        previous = node;
        node = header[2];
        /* 0x4417e0 removes state 1 and pending deletions. Flag 8 calls
         * the hit callback in graze-only mode (0x455e10, last argument 1). */
        if (header[4] == 1 || (header[3] & 0x0e) || header[0] == LASER_BEAM_VTABLE)
            continue;
        memcpy(geometry, header + LASER_POS / 4, sizeof(geometry));
        laser.x = geometry[0];
        laser.y = geometry[1];
        laser.angle = geometry[6];
        laser.length = geometry[7];
        laser.width = geometry[8];
        laser.id = header[0x80 / 4];
        if (!isfinite(laser.width))
            return invalid("Invalid laser width");
        if (header[0] == LASER_CURVE_VTABLE) {
            laser.kind = TH15_LASER_CURVE;
            if (laser.width <= 0)
                continue;
            failure = curve_laser(session, object, laser, out);
            if (failure.tag != TH15_OK)
                return failure;
            continue;
        }
        if (header[0] != LASER_LINE_VTABLE && header[0] != LASER_INFINITE_VTABLE)
            return invalid("Unknown laser type");
        if (!isfinite(laser.length) || !isfinite(laser.x) || !isfinite(laser.y) || !isfinite(laser.angle))
            return invalid("Invalid laser geometry");
        if (laser.length <= 16)
            continue;
        if (header[0] == LASER_LINE_VTABLE) {
            uint32_t flags;
            float rate, target;
            laser.kind = TH15_LASER_LINE;
            if (laser.width <= 3)
                continue;
            if (!READ(object + LASER_LINE_FLAGS, flags) || !READ(object + LASER_TARGET, target) ||
                (!have_speed && !READ(GAME_SPEED, speed)))
                return failure;
            have_speed = true;
            laser.track = object;
            memcpy(&laser.age, header + LASER_AGE / 4, sizeof(laser.age));
            memcpy(&rate, header + LASER_RATE / 4, sizeof(rate));
            if (!isfinite(target) || !isfinite(rate) || !isfinite(speed) || !isfinite(rate * speed))
                return invalid("Invalid line laser motion");
            laser.dx = geometry[(LASER_VELOCITY - LASER_POS) / 4] * speed;
            laser.dy = geometry[(LASER_VELOCITY - LASER_POS) / 4 + 1] * speed;
            if (!isfinite(laser.dx) || !isfinite(laser.dy))
                return invalid("Invalid line laser velocity");
            laser.max_length = fmaxf(target, laser.length);
            if (laser.length < target)
                laser.growth = fmaxf(0, rate * speed);
            /* 0x443640 trims both ends unless flag 2 is set. */
            if (!(flags & 2)) {
                float shift = laser.length / 10;
                laser.growth_inset = 0.125f;
                laser.x += cosf(laser.angle) * shift;
                laser.y += sinf(laser.angle) * shift;
                laser.length = laser.length * 4 / 5;
                /* Preserve equality at the native cap despite float rounding. */
                laser.max_length = laser.max_length * 4 / 5;
                laser.growth = laser.growth * 4 / 5;
            }
            laser.width = laser.width <= 32 ? laser.width * 0.5f : laser.width - (laser.width + 16) * 0.5f;
        }
        else {
            int32_t timing[4];
            laser.kind = TH15_LASER_INFINITE;
            laser.phase = (int)header[4];
            if (laser.phase != 2 && laser.phase != 3 && laser.phase != 4 && laser.phase != 5)
                continue;
            if (!READ(object + LASER_FULL_WIDTH, laser.full_width) || !READ(object + LASER_WARNING, timing) ||
                (!have_speed && !READ(GAME_SPEED, speed)))
                return failure;
            have_speed = true;
            laser.track = object;
            memcpy(&laser.timer, header + LASER_PHASE_TIMER / 4, sizeof(laser.timer));
            memcpy(&laser.phase_time, header + LASER_PHASE_TIME / 4, sizeof(laser.phase_time));
            laser.warning = timing[0];
            laser.widening = timing[1];
            laser.active = timing[2];
            laser.fade = timing[3];
            laser.raw_width = laser.width;
            laser.clock_rate = speed;
            if (!isfinite(laser.full_width) || laser.full_width < 0 || laser.raw_width < 0 ||
                !isfinite(laser.phase_time) || laser.phase_time < 0 || laser.timer < 0 || !isfinite(speed) || speed < 0)
                return invalid("Invalid infinite laser timing");
            /* Keep warnings even with zero current width. Collision eligibility
             * is phase 2/4, independently of visual width (0x445b63). */
            laser.length *= 0.9f;
            laser.width = laser.width <= 32 ? laser.width * 0.5f : laser.width - (laser.width + 16) / 3;
        }
        if (!isfinite(laser.x) || !isfinite(laser.y) || !isfinite(laser.length))
            return invalid("Invalid laser rectangle");
        if (!append_laser(out, laser))
            return (th15_result){.tag = TH15_NO_MEMORY};
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result items(const th15_session *session, uint32_t manager, th15_item_array *out) {
    th15_result failure;
    unsigned char batch[ITEM_BATCH * ITEM_STRIDE];
    const uintptr_t base = (uintptr_t)manager + ITEM_FIRST + ITEM_POS;
    for (unsigned first = 0; first < ITEM_COUNT; first += ITEM_BATCH) {
        const unsigned remaining = ITEM_COUNT - first;
        const unsigned count = remaining < ITEM_BATCH ? remaining : ITEM_BATCH;
        const size_t size = (count - 1) * ITEM_STRIDE + ITEM_KIND - ITEM_POS + sizeof(uint32_t);
        if (!th15_read_memory(session, base + first * ITEM_STRIDE, batch, size, &failure))
            return failure;
        for (unsigned j = 0; j < count; ++j) {
            const unsigned char *slot = batch + j * ITEM_STRIDE;
            th15_item item;
            memcpy(&item.state, slot + (ITEM_STATE - ITEM_POS), sizeof(item.state));
            /* 0 is free, and 5 is a waiting slot (0x440bf0 activates it). */
            if (item.state < 1 || item.state > 4)
                continue;
            memcpy(&item.x, slot, sizeof(item.x));
            memcpy(&item.y, slot + sizeof(item.x), sizeof(item.y));
            memcpy(&item.kind, slot + (ITEM_KIND - ITEM_POS), sizeof(item.kind));
            if (!isfinite(item.x) || !isfinite(item.y))
                return invalid("Invalid item position");
            if (!append_item(out, item))
                return (th15_result){.tag = TH15_NO_MEMORY};
        }
    }
    return (th15_result){.tag = TH15_OK};
}

static th15_result read_snapshot_once(const th15_session *session, th15_snapshot *out, bool include_items) {
    th15_result failure;
    uint32_t player, parameters, targets, shots, beams, drops, bomb, hud;
    int active, blocked, count;
    float pos[2];
    if (!out)
        return (th15_result){.tag = TH15_INVALID_ARGUMENT};
    th15_snapshot_clear(out);
    if (!session)
        return (th15_result){.tag = TH15_INVALID_SESSION};
    if (!READ(PLAYER, player) || !READ(ENEMIES, targets) || !READ(BULLETS, shots) || !READ(LASERS, beams) ||
        (include_items && !READ(ITEMS, drops)))
        return failure;
    if (!player || !targets || !shots || !beams || (include_items && !drops))
        return (th15_result){.tag = TH15_NOT_LOADED};
    if (!READ(player + POSITION, pos) || !READ(player + PARAMETERS, parameters))
        return failure;
    if (!parameters)
        return (th15_result){.tag = TH15_NOT_LOADED};
    if (!READ(parameters + RADIUS, out->base_radius) || !READ(SCORE, out->score) || !READ(POWER, out->power) ||
        !READ(MAX_POWER, out->max_power) || !READ(LIVES, out->lives) || !READ(BOMBS, out->bombs))
        goto failed;
    if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(out->base_radius) || out->base_radius <= 0) {
        failure = invalid("Invalid player geometry");
        goto failed;
    }
    if (!READ(player + PLAYER_STATE, out->player_state) || !READ(player + STATE_AGE, out->state_age) ||
        !READ(player + INVULNERABILITY, out->invulnerability) || !READ(BOMB_MANAGER, bomb) || !READ(HUD, hud))
        goto failed;
    /* A missing gate manager disables bombs but does not invalidate geometry. */
    if (bomb && hud) {
        if (!READ(bomb + BOMB_ACTIVE, active) || !READ(hud + HUD_BLOCKED, blocked) ||
            !READ(targets + ENEMY_COUNT, count))
            goto failed;
        /* 0x414a80 rejects 1, but 0x414900 requires exactly zero to start. */
        out->bomb_gate = active == 0 && !blocked && count != 0;
    }
    out->x = pos[0];
    out->y = pos[1];
    failure = enemies(session, targets, out);
    if (failure.tag == TH15_OK)
        failure = bullets(session, shots, &out->bullets);
    if (failure.tag == TH15_OK)
        failure = lasers(session, beams, &out->lasers);
    if (failure.tag == TH15_OK && include_items)
        failure = items(session, drops, &out->items);
failed:
    if (failure.tag != TH15_OK)
        th15_snapshot_clear(out);
    return failure;
}

static th15_result read_snapshot(const th15_session *session, th15_snapshot *out, bool include_items) {
    /* 0x4417e0 rewrites next and previous separately, then frees the
     * removed node. A concurrent read may see inconsistent links or a
     * partial copy. Restart from the managers, never splice two walks or
     * return a partial hazard list. Bound retries to protect input latency. */
    th15_result result;
    for (unsigned attempt = 0; attempt < 3; ++attempt) {
        result = read_snapshot_once(session, out, include_items);
        if (result.tag == TH15_INVALID_DATA)
            continue;
        if (result.tag != TH15_WIN32_ERROR || result.value.win32_error != ERROR_PARTIAL_COPY)
            break;
    }
    return result;
}

th15_result th15_read_snapshot(const th15_session *session, th15_snapshot *out) {
    return read_snapshot(session, out, false);
}

th15_result th15_read_snapshot_with_items(const th15_session *session, th15_snapshot *out) {
    return read_snapshot(session, out, true);
}
