#include "../../../src/th15/snapshot.c"

/* Independent fixture addresses in a synthetic 32-bit address space. */
static unsigned char memory[0x1000000];
static uintptr_t fault;
static bool unlink_middle_laser;
static unsigned partial_reads, laser_walks;
static bool deny_laser_read;

bool th15_read_memory(const th15_session *session, uintptr_t address, void *out, size_t size, th15_result *failure) {
    (void)session;
    /* Failed reads may modify the destination; the reader must discard it. */
    memset(out, 0xa5, size);
    if (address == 0x80014) {
        ++laser_walks;
        if (deny_laser_read) {
            *failure = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = ERROR_ACCESS_DENIED};
            return false;
        }
    }
    if (address == 0xe040 && partial_reads) {
        --partial_reads;
        *failure = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = ERROR_PARTIAL_COPY};
        return false;
    }
    if ((fault && address <= fault && fault - address < size) || address > sizeof(memory) - size) {
        *failure = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = 299};
        return false;
    }
    memcpy(out, memory + address, size);
    /* The reader has already copied B in A -> B -> C. The game removes B
     * before the reader sees C's new backlink to A (0x4417e0). */
    if (unlink_middle_laser && address == 0xb000) {
        memcpy(memory + 0xa008, &(uint32_t){0xc000}, 4);
        memcpy(memory + 0xc004, &(uint32_t){0xa000}, 4);
        unlink_middle_laser = false;
    }
    return true;
}

#define PUT(a, v) memcpy(memory + (a), &(uint32_t){v}, 4)
#include "test.h"

static void setup_scene(void) {
    PUT(0x4e9bb4, 0x1000);
    PUT(0x11ec, 1);
    PUT(0x11f4, 6);
    PUT(0x1034, 2);
    PUT(0x4e9bb8, 0x10000);
    PUT(0x4e73fc, 814);
    PUT(0x4e7794, 0x104);
    PUT(0x3c008, 0x2000);
    memcpy(memory + 0x2004, &(float){2}, 4);
    memcpy(memory + 0x10618, (float[]){-6, 400}, 8);
    PUT(0x4e7440, 102);
    PUT(0x4e745c, 3);
    PUT(0x4e9a80, 0x40000);
    PUT(0x40180, 0x514f4);
    PUT(0x514f4, 0x50000);
    memcpy(memory + 0x51250, (float[]){94, 197}, 8);
    memcpy(memory + 0x51324, (float[]){16, 20}, 8);
    PUT(0x4e9a6c, 0x60000);
    PUT(0x4e9ba0, 0x80000);
    PUT(0x4e9a9c, 0x90000);
    /* Ordinary and special pools are contiguous, including the last slot. */
    memcpy(memory + 0x90c30, (float[]){19, 84}, 8);
    PUT(0x90c74, 1);
    PUT(0x90c78, 2);
    PUT(0x90c74 + 0xc88, 5);
    memcpy(memory + 0x90c30 + 4695 * 0xc88, (float[]){-20, 200}, 8);
    PUT(0x90c74 + 4695 * 0xc88, 3);
    PUT(0x90c78 + 4695 * 0xc88, 9);
    PUT(0x6006c, 0x70010);
    PUT(0x70010, 0x70000);
    PUT(0x70020, 0x53);
    PUT(0x70c8a, 2);
    PUT(0x7146c, 5);
    memcpy(memory + 0x70c38, (float[]){-27, 243, 0, 1, 2, 0, 0, 0, 4, 6}, 40);
    memcpy(memory + 0x71438, &(float){1.5f}, 4);
}

static void setup_lasers(void) {
    const float angle = 1.57079632679f;
    PUT(0x80014, 0xa000);
    PUT(0xa000, 0x4cc964);
    PUT(0xa004, 0x8000c);
    PUT(0xa008, 0xb000);
    PUT(0xa080, 17);
    PUT(0xa044, 47);
    memcpy(memory + 0x4e73e8, &(float){0.5f}, 4);
    memcpy(memory + 0xa078, &(float){6}, 4);
    memcpy(memory + 0xa5e4, &(float){300}, 4);
    memcpy(memory + 0xa054, (float[]){10, 20, 0, 6, -1, 0, angle, 100, 40}, 36);
    PUT(0xb000, 0x4cc8f8);
    PUT(0xb004, 0xa000);
    PUT(0xb008, 0xc000);
    PUT(0xb010, 2);
    PUT(0xb01c, 7);
    memcpy(memory + 0xb020, &(float){7}, 4);
    memcpy(memory + 0xb5fc, &(float){48}, 4);
    PUT(0xb604, 20);
    PUT(0xb608, 30);
    PUT(0xb60c, 60);
    PUT(0xb610, 30);
    memcpy(memory + 0xb054, (float[]){12, 15, 0, 0, 0, 0, angle, 100, 28}, 36);
    PUT(0xc000, 0x4cc820);
    PUT(0xc004, 0xb000);
    PUT(0xc080, 34);
    memcpy(memory + 0xc074, &(float){20}, 4);
    PUT(0xc5f4, 4);
    PUT(0xd53c, 0xe000);
    memcpy(memory + 0xe000, (float[]){0, 20, 0, 0, 0, 0, 0, 10}, 32);
    memcpy(memory + 0xe020, (float[]){10, 20, 0, 0, 0, 0, 0, 12}, 32);
    memcpy(memory + 0xe040, (float[]){22, 20, 0, 0, 0, 0, angle, 20}, 32);
}

static void check_status_and_not_loaded(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_status status;
    PUT(0x4e9bb8, 0);
    CHECK(th15_read_snapshot(session, s).tag == TH15_NOT_LOADED);
    PUT(0x4e9bb8, 0x10000);
    CHECK(th15_read_status(session, &status).tag == TH15_OK && status.loaded && status.clock == 814);
    CHECK(status.menu == 1 && status.page == 6 && status.cursor == 2 && status.mode == 0x100);
}

static void check_player_and_contacts(test_context *test, const th15_session *session, th15_snapshot *s) {
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK);
    CHECK(s->x == -6 && s->y == 400 && s->base_radius == 2 && s->power == 102 && s->bombs == 3);
    CHECK(s->enemies.size == 1 && s->enemies.data[0].x == 94 && s->enemies.data[0].y == 197);
    CHECK(s->contacts.size == 1 && s->contacts.data[0].shape == TH15_CONTACT_CIRCLE &&
          s->contacts.data[0].size_x == 16 && s->contacts.data[0].size_y == 20 && s->contacts.data[0].x == 94);
    CHECK(!s->bomb_gate);
    PUT(0x26220, 4);
    PUT(0x10630, 1);
    PUT(0x26284, 5);
    PUT(0x4e9a68, 0x3000);
    PUT(0x4e9a8c, 0x4000);
    PUT(0x4018c, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->bomb_gate);
    CHECK(s->player_state == 4 && s->state_age == 1 && s->invulnerability == 5);
    PUT(0x3024, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bomb_gate);
    PUT(0x3024, 2);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bomb_gate);
    PUT(0x3024, 0);
    PUT(0x41b8, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bomb_gate);
    PUT(0x41b8, 0);
    PUT(0x4018c, 0);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bomb_gate);
    PUT(0x4018c, 4);
    fault = 0x3024;
    CHECK(th15_read_snapshot(session, s).tag == TH15_WIN32_ERROR && !s->player_state && !s->bomb_gate);
    fault = 0;
    PUT(0x5526c, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->enemies.size && s->contacts.size == 1);
    PUT(0x5526c, 2);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->enemies.size == 1 && !s->contacts.size);
    PUT(0x5526c, 0x02000000);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->contacts.size);
    PUT(0x5526c, 0x1000);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->contacts.size == 1 &&
            s->contacts.data[0].shape == TH15_CONTACT_ORIENTED_BOX);
    PUT(0x55730, 0x427000);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->contacts.size == 1 &&
            s->contacts.data[0].shape == TH15_CONTACT_CUSTOM && !s->contacts.data[0].size_x);
    PUT(0x5521c, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->contacts.size);
}

static void check_items_and_bullet_hit_tests(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_bullet *allocation;
    CHECK(!s->items.size);
    REQUIRE(th15_read_snapshot_with_items(session, s).tag == TH15_OK);
    REQUIRE(s->bullets.size == 1 && s->bullets.data && s->items.size == 2 && s->items.data);
    CHECK(s->items.data[0].x == 19 && s->items.data[0].y == 84 && s->items.data[0].kind == 2);
    CHECK(s->items.data[1].x == -20 && s->items.data[1].y == 200 && s->items.data[1].kind == 9 &&
          s->items.data[1].state == 3);
    REQUIRE(s->bullets.size == 1);
    allocation = s->bullets.data;
    CHECK(allocation->state == 2 && allocation->timer == 5 && allocation->size_x == 6 && allocation->size_y == 9);
    CHECK(allocation->x == -27 && allocation->y == 243 && allocation->dx == 1 && allocation->dy == 2);
    CHECK(!allocation->hit_test_enabled);
    PUT(0x7146c, 7);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bullets.data[0].hit_test_enabled);
    PUT(0x7146c, 8);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x153);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x202);
    PUT(0x70c8a, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x42);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->bullets.data[0].size_x == 6 &&
            s->bullets.data[0].size_y == 9 && s->bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x12);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->bullets.data[0].size_x == 4 &&
            s->bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x0a);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->bullets.data[0].hit_test_enabled);
    PUT(0x5526c, 0x20);
    PUT(0x70c8a, 3);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->enemies.size && !s->bullets.size);
    PUT(0x70c8a, 1);
    PUT(0x70020, 2);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && allocation == s->bullets.data &&
            s->bullets.data[0].size_x == 4);
    CHECK(s->bullets.data[0].hit_test_enabled);
}

static void check_read_failures_and_list_cycles(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_result result;
    fault = 0x90c74 + 4695 * 0xc88;
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->items.size);
    CHECK(th15_read_snapshot_with_items(session, s).tag == TH15_WIN32_ERROR && !s->items.size && !s->bullets.size);
    fault = 0x71438;
    result = th15_read_snapshot(session, s);
    CHECK(result.tag == TH15_WIN32_ERROR && result.value.win32_error == 299 && !s->bullets.size && !s->power);
    fault = 0;
    PUT(0x70014, 0x70010);
    CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA);
    PUT(0x70014, 0);
}

static void check_laser_geometry_and_phases(test_context *test, const th15_session *session, th15_snapshot *s) {
    const float angle = 1.57079632679f;
    th15_laser *laser;
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 4);
    laser = s->lasers.data;
    CHECK(laser[0].kind == TH15_LASER_LINE && laser[0].id == 17 && laser[0].angle == angle &&
          fabsf(laser[0].x - 10) < 0.001f && laser[0].y == 30 && laser[0].width == 12 && laser[0].length == 80);
    CHECK(laser[0].track == 0xa000 && laser[0].age == 47 && laser[0].max_length == 240 &&
          fabsf(laser[0].growth - 2.4f) < 0.001f);
    CHECK(laser[0].dx == 3 && laser[0].dy == -0.5f && laser[0].growth_inset == 0.125f);
    CHECK(laser[1].track == 0xb000 && !laser[2].track);
    CHECK(laser[1].phase == 2 && laser[1].timer == 7 && laser[1].phase_time == 7 && laser[1].warning == 20 &&
          laser[1].widening == 30 && laser[1].active == 60 && laser[1].fade == 30 && laser[1].full_width == 48 &&
          laser[1].raw_width == 28 && laser[1].clock_rate == 0.5f);
    CHECK(laser[1].kind == TH15_LASER_INFINITE && laser[1].x == 12 && laser[1].y == 15 && laser[1].width == 14 &&
          laser[1].length == 90);
    CHECK(laser[2].kind == TH15_LASER_CURVE && laser[2].id == 34 && laser[2].x == 16 && laser[2].width == 10 &&
          laser[2].length == 12);
    CHECK(laser[3].kind == TH15_LASER_CURVE && laser[3].id == 34 && laser[3].angle == angle && laser[3].y == 30);
    PUT(0xb010, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 4);
    for (unsigned phase = 3; phase <= 5; ++phase) {
        PUT(0xb010, phase);
        memcpy(memory + 0xb074, &(float){0}, 4);
        REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 4);
        CHECK(laser[1].phase == (int)phase && laser[1].track == 0xb000 && laser[1].width == 0 &&
              laser[1].full_width == 48 && laser[1].length == 90 && laser[1].x == 12 && laser[1].y == 15);
    }
}

static void check_infinite_laser_validation(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_laser *laser = s->lasers.data;
    for (unsigned i = 0; i < 5; ++i) {
        const uintptr_t address[] = {0xb5fc, 0xb074, 0xb020, 0xb01c, 0x4e73e8};
        uint32_t saved;
        memcpy(&saved, memory + address[i], 4);
        if (i != 3)
            memcpy(memory + address[i], &(float){NAN}, 4);
        else
            PUT(address[i], UINT32_MAX);
        CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size && !s->bullets.size);
        memcpy(memory + address[i], &saved, 4);
        fault = address[i];
        CHECK(th15_read_snapshot(session, s).tag == TH15_WIN32_ERROR && !s->lasers.size && !s->bullets.size);
        fault = 0;
    }
    PUT(0xb604, UINT32_MAX);
    PUT(0xb608, UINT32_MAX);
    PUT(0xb60c, UINT32_MAX);
    PUT(0xb610, UINT32_MAX);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && laser[1].warning == -1 && laser[1].widening == -1 &&
            laser[1].active == -1 && laser[1].fade == -1);
    PUT(0xb604, 20);
    PUT(0xb608, 30);
    PUT(0xb60c, 60);
    PUT(0xb610, 30);
}

static void check_laser_visibility_and_length(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_laser *laser = s->lasers.data;
    PUT(0xb010, 3);
    memcpy(memory + 0xb070, &(float){16}, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 3);
    memcpy(memory + 0xb070, &(float){16.001f}, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 4 && laser[1].length > 14.4f &&
            laser[1].x == 12 && laser[1].y == 15);
    memcpy(memory + 0xb070, &(float){100}, 4);
    PUT(0xb00c, 8);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 3);
    PUT(0xb00c, 0);
    PUT(0xb010, 1);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 3);
    PUT(0xb010, 4);
    memcpy(memory + 0xb074, &(float){28}, 4);
}

static void check_laser_unlink_retry_and_access_denied(test_context *test, const th15_session *session,
                                                       th15_snapshot *s) {
    th15_result result;
    unlink_middle_laser = true;
    REQUIRE(th15_read_snapshot_with_items(session, s).tag == TH15_OK && !unlink_middle_laser);
    REQUIRE(s->bullets.size == 1 && s->items.size == 2 && s->lasers.size == 3 && s->lasers.data);
    CHECK(s->lasers.data[0].id == 17 && s->lasers.data[1].id == 34 && s->lasers.data[2].id == 34);
    PUT(0xc004, 0xb000);
    laser_walks = 0;
    CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size && !s->bullets.size);
    CHECK(laser_walks == 3);
    PUT(0xa008, 0xb000);
    laser_walks = 0;
    deny_laser_read = true;
    result = th15_read_snapshot(session, s);
    CHECK(result.tag == TH15_WIN32_ERROR && result.value.win32_error == ERROR_ACCESS_DENIED);
    CHECK(laser_walks == 1 && !s->bullets.size);
    deny_laser_read = false;
}

static void check_line_laser_growth_and_validation(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_laser *laser = s->lasers.data;
    PUT(0xa608, 2);
    PUT(0xb00c, 8); /* Graze-only gating still excludes timed warnings. */
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 3 && s->lasers.data == laser);
    CHECK(laser[0].length == 100 && laser[0].x == 10 && laser[0].y == 20);
    CHECK(laser[0].growth == 3 && laser[0].max_length == 300);
    memcpy(memory + 0xa5e4, &(float){100}, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && laser[0].growth == 0 && laser[0].max_length == 100);
    CHECK(laser[0].growth_inset == 0 && laser[0].dx == 3 && laser[0].dy == -0.5f);
    PUT(0xa608, 0);
    memcpy(memory + 0xa070, &(float){303}, 4);
    memcpy(memory + 0xa5e4, &(float){303}, 4);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && laser[0].growth == 0 &&
            laser[0].max_length == laser[0].length);
    PUT(0xa608, 2);
    memcpy(memory + 0xa070, &(float){100}, 4);
    memcpy(memory + 0xa5e4, &(float){100}, 4);
    for (unsigned i = 0; i < 5; ++i) {
        const uintptr_t address[] = {0xa060, 0xa064, 0xa078, 0xa5e4, 0x4e73e8};
        float saved;
        memcpy(&saved, memory + address[i], 4);
        memcpy(memory + address[i], &(float){NAN}, 4);
        CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size);
        memcpy(memory + address[i], &saved, 4);
        fault = address[i];
        CHECK(th15_read_snapshot(session, s).tag == TH15_WIN32_ERROR && !s->lasers.size);
        fault = 0;
    }
}

static void check_curve_retries_and_invalid_lists(test_context *test, const th15_session *session, th15_snapshot *s) {
    th15_result result;
    PUT(0xb00c, 8);
    partial_reads = 2;
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !partial_reads && s->lasers.size == 3);
    partial_reads = 4;
    result = th15_read_snapshot(session, s);
    CHECK(result.tag == TH15_WIN32_ERROR && result.value.win32_error == ERROR_PARTIAL_COPY);
    CHECK(partial_reads == 1 && !s->lasers.size && !s->bullets.size);
    partial_reads = 0;
    PUT(0xc5f4, 4097);
    CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size);
    PUT(0xc000, 0x4cc88c);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && s->lasers.size == 1);
    PUT(0xa00c, 8);
    REQUIRE(th15_read_snapshot(session, s).tag == TH15_OK && !s->lasers.size);
    PUT(0xa00c, 0);
    PUT(0xc000, 0xdeadbeef);
    CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size);
    PUT(0xc000, 0x4cc88c);
    PUT(0xc008, 0xc000);
    CHECK(th15_read_snapshot(session, s).tag == TH15_INVALID_DATA && !s->lasers.size);
}

static void run_scene(test_context *test, bool lasers,
                      void (*check)(test_context *, const th15_session *, th15_snapshot *)) {
    th15_session session = {0};
    th15_snapshot snapshot;
    memset(memory, 0, sizeof(memory));
    fault = 0;
    unlink_middle_laser = deny_laser_read = false;
    partial_reads = laser_walks = 0;
    setup_scene();
    if (lasers)
        setup_lasers();
    th15_snapshot_init(&snapshot);
    /* Allocate once for laser checks that retain pointers across refreshes. */
    if (!lasers || test_check(test, th15_read_snapshot(&session, &snapshot).tag == TH15_OK && snapshot.lasers.size == 4,
                              "initial laser fixture", __FILE__, __LINE__))
        check(test, &session, &snapshot);
    th15_snapshot_destroy(&snapshot);
    th15_snapshot_destroy(&snapshot);
}

static void test_status_and_not_loaded(test_context *test) {
    run_scene(test, false, check_status_and_not_loaded);
}

static void test_player_and_contacts(test_context *test) {
    run_scene(test, false, check_player_and_contacts);
}

static void test_items_and_bullet_hit_tests(test_context *test) {
    run_scene(test, false, check_items_and_bullet_hit_tests);
}

static void test_read_failures_and_list_cycles(test_context *test) {
    run_scene(test, false, check_read_failures_and_list_cycles);
}

static void test_laser_geometry_and_phases(test_context *test) {
    run_scene(test, true, check_laser_geometry_and_phases);
}

static void test_infinite_laser_validation(test_context *test) {
    run_scene(test, true, check_infinite_laser_validation);
}

static void test_laser_visibility_and_length(test_context *test) {
    run_scene(test, true, check_laser_visibility_and_length);
}

static void test_laser_unlink_retry_and_access_denied(test_context *test) {
    run_scene(test, true, check_laser_unlink_retry_and_access_denied);
}

static void test_line_laser_growth_and_validation(test_context *test) {
    run_scene(test, true, check_line_laser_growth_and_validation);
}

static void test_curve_retries_and_invalid_lists(test_context *test) {
    run_scene(test, true, check_curve_retries_and_invalid_lists);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_status_and_not_loaded);
    RUN_TEST(&context, test_player_and_contacts);
    RUN_TEST(&context, test_items_and_bullet_hit_tests);
    RUN_TEST(&context, test_read_failures_and_list_cycles);
    RUN_TEST(&context, test_laser_geometry_and_phases);
    RUN_TEST(&context, test_infinite_laser_validation);
    RUN_TEST(&context, test_laser_visibility_and_length);
    RUN_TEST(&context, test_laser_unlink_retry_and_access_denied);
    RUN_TEST(&context, test_line_laser_growth_and_validation);
    RUN_TEST(&context, test_curve_retries_and_invalid_lists);
    return test_result(&context);
}
