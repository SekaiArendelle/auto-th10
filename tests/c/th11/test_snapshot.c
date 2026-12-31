#include "../../../src/th11/internal.h"
#include <math.h>
#include <string.h>

/* Model the 32-bit list independently of the host pointer size. */
typedef struct {
    unsigned char rows[2][100];
    unsigned char timing[28];
    float moving_caps[2], game_speed;
    unsigned char enemy[0x2678];
    unsigned char bullet[0x910];
    bool missing, broken;
    uint32_t dialogue_flags;
} fixture;

bool th11_read_memory(const th11_session *session, uintptr_t at, void *out, size_t size, th11_result *failure) {
    const fixture *scene = session->process;
    const uint32_t manager = 0x1000, first = 0x2000;
    if (at == 0x4a8eb4 && size == 4) {
        uint32_t player = scene->missing ? 0 : 0x10000;
        memcpy(out, &player, size);
    }
    else if (at == 0x4a8eb0 && size == 4)
        memcpy(out, &manager, size);
    else if (at == 0x4a8d84 && size == 4) {
        const uint32_t dialogue = 0x30000;
        memcpy(out, &dialogue, size);
    }
    else if (at == 0x34420 && size == 4)
        memcpy(out, &scene->dialogue_flags, size);
    else if (at == 0x1004 || at == 0x1038 || at == 0x4a5734 || at == 0x4a5718 || at == 0x4a5728 || at == 0x1087c ||
             at == 0x10890 || at == 0x4a56e4 || at == 0x4a56e8 || at == 0x4a5748 || at == 0x4a574c || at == 0x10928 ||
             at == 0x10948 || at == 0x18bb4 || at == 0x4a8d64 || at == 0x34438)
        memset(out, 0, size);
    else if ((at == 0x4a8d68 || at == 0x4a8e90) && size == 4) {
        uint32_t base = at == 0x4a8d68 ? 0x1000000 : 0x2000000;
        memcpy(out, &base, size);
    }
    else if (at >= 0x1000064 && at < 0x1000064 + 2000 * 0x910 && size % 0x910 == 0) {
        memset(out, 0, size);
        if (at == 0x1000064)
            memcpy(out, scene->bullet, sizeof(scene->bullet));
    }
    else if (!scene->broken && at >= 0x2000014 && at < 0x2000014 + 2198 * 0x478 && size % 0x478 == 0) {
        unsigned char *slots = out;
        memset(out, 0, size);
        if (at == 0x2000014) {
            slots[0x464] = 1;
            slots[0x468] = 9;
        }
    }
    else if (at == 0x4a8d7c && size == 4)
        memcpy(out, &manager, size);
    else if (at == manager + 0x68 && size == 4)
        memcpy(out, &first, size);
    else if (at == first && size == 8) {
        const uint32_t links[] = {0x5000, 0};
        memcpy(out, links, size);
    }
    else if (at >= 0x5000 && at < 0x5000 + sizeof(scene->enemy) && size <= sizeof(scene->enemy) - (at - 0x5000))
        memcpy(out, scene->enemy + (at - 0x5000), size);
    else if (at == 0x4a8e94 && size == 4)
        memcpy(out, &manager, size);
    else if (at == manager + 0x18 && size == 4)
        memcpy(out, &first, size);
    else if ((at == first || at == 0x3000) && size == sizeof(scene->rows[0]))
        memcpy(out, scene->rows[at != first], size);
    else if (at == 0x4a7948 && size == sizeof(float))
        memcpy(out, &scene->game_speed, size);
    else if ((at == first + 0x450 || at == 0x3450) && size == sizeof(float))
        memcpy(out, &scene->moving_caps[at == 0x3450], size);
    else if (at == first + 0x460 && size == sizeof(scene->timing))
        memcpy(out, scene->timing, size);
    else {
        *failure = (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = ERROR_INVALID_ADDRESS};
        return false;
    }
    return true;
}

#include "../../../src/th11/snapshot.c"

#include "test.h"

static void setup_scene(fixture *scene) {
    const float sizes[] = {40, 40, 16, 16};
    const float hitbox[] = {14, 6};
    const uint32_t type = 0x494a64, next = 0x3000;
    const float origin[] = {-77, 115};
    const float geometry[][3] = {{3.125f, 7.875f, 12}, {0, 128, 16}};
    for (int i = 0; i < 2; i++) {
        memcpy(scene->rows[i], &type, sizeof(type));
        memcpy(scene->rows[i] + 0x3c, origin, sizeof(origin));
        memcpy(scene->rows[i] + 0x54, geometry[i], sizeof(geometry[i]));
    }
    scene->game_speed = 0.5f;
    scene->moving_caps[0] = 128;
    scene->moving_caps[1] = 256;
    memcpy(scene->rows[0] + 0x18, &(int32_t){17}, 4);
    memcpy(scene->rows[0] + 0x48, (float[]){-4, 2}, 8);
    memcpy(scene->rows[0] + 0x60, &(float){8}, 4);
    memcpy(scene->rows[0] + 8, &next, sizeof(next));
    memcpy(scene->enemy + 0x110c, sizes, sizeof(sizes));
    memcpy(scene->bullet + 0x45c, hitbox, sizeof(hitbox));
}

static void check_moving_lasers_and_storage(test_context *test, fixture *scene, const th11_session *session,
                                            th11_snapshot *s) {
    th11_status status;
    th11_enemy *storage;
    CHECK(th11_read_status(session, &status).tag == TH11_OK && status.loaded && !status.cleared);
    scene->dialogue_flags = 0x236;
    CHECK(th11_read_status(session, &status).tag == TH11_OK && status.cleared);
    scene->dialogue_flags = 0;
    REQUIRE(th11_read_snapshot(session, s).tag == TH11_OK);
    REQUIRE(s->lasers.size == 2 && s->lasers.data);
    CHECK(!s->lasers.data[0].timed && s->lasers.data[0].angle == 3.125f);
    CHECK(s->lasers.data[0].track == 0x2000 && s->lasers.data[1].track == 0x3000);
    CHECK(s->lasers.data[0].timer == 17 && s->lasers.data[0].growth == 4);
    CHECK(s->lasers.data[0].max_length == 128 && s->lasers.data[1].max_length == 256);
    CHECK(s->lasers.data[0].dx == -2 && s->lasers.data[0].dy == 1);
    CHECK(s->items.size == 1 && s->items.data[0].kind == 9);
    storage = s->enemies.data;
    th11_snapshot_clear(s);
    CHECK(storage && s->enemies.data == storage && !s->enemies.size && !s->lasers.size);
}

static void check_timed_lasers_and_contact_modes(test_context *test, fixture *scene, const th11_session *session,
                                                 th11_snapshot *s) {
    const uint32_t flags[] = {0, 2, 0x400000, 0, 0, 0x20};
    const int timers[] = {-1, 0, 0, 1, 0, 0};
    const uint32_t callbacks[] = {0, 0, 0, 0, 1, 0};
    const unsigned char shots[] = {0, 8, 10, 2, 0x12, 2};
    const uint32_t timed = 0x494abc;
    const uint32_t phases[] = {3, 4, 2, 2, 2, 5};
    const float widths[] = {2, 8, 16, 32, 56, 8};
    th11_enemy *storage;
    REQUIRE(th11_read_snapshot(session, s).tag == TH11_OK);
    storage = s->enemies.data;
    memcpy(scene->rows[0], &timed, sizeof(timed));
    memcpy(scene->rows[0] + 0x18, &(int32_t){7}, 4);
    memcpy(scene->rows[0] + 0x60, &(float){8}, 4);
    memcpy(scene->timing, (float[]){460, 0, 16}, 12);
    memcpy(scene->timing + 16, (int32_t[]){180, 20, 50}, 12);
    for (size_t i = 0; i < sizeof(shots); i++) {
        memcpy(scene->enemy + 0x25bc, flags + i, sizeof(flags[i]));
        memcpy(scene->enemy + 0x25ac, timers + i, sizeof(timers[i]));
        memcpy(scene->enemy + 0x2674, callbacks + i, sizeof(callbacks[i]));
        memcpy(scene->rows[0] + 0x0c, phases + i, sizeof(phases[i]));
        memcpy(scene->rows[0] + 0x5c, widths + i, sizeof(widths[i]));
        scene->bullet[0] = shots[i];
        scene->bullet[0x4b2] = i == 5 ? 3 : 1;
        REQUIRE(th11_read_snapshot(session, s).tag == TH11_OK);
        REQUIRE(s->enemies.size == (i == 5 ? 0u : 1u));
        if (i < 5) {
            const th11_enemy *e = s->enemies.data;
            REQUIRE(e);
            CHECK(e == storage && e->width == 40 && e->height == 40 && e->flags == flags[i] &&
                  e->contact_timer == timers[i]);
            CHECK(e->contact == (i == 0 ? TH11_CONTACT_CIRCLE : i == 4 ? TH11_CONTACT_CUSTOM : TH11_CONTACT_DISABLED));
            CHECK(e->contact_radius == (i == 0 ? 8 : 0));
        }
        CHECK(s->bullets.size == ((i == 3 || i == 4) ? 1u : 0u));
        if (s->bullets.size) {
            const th11_bullet *b = s->bullets.data;
            REQUIRE(b);
            CHECK(b->flags == shots[i] && b->circular == (i == 4) && b->width == (i == 4 ? 28 : 14) &&
                  b->height == (i == 4 ? 28 : 6));
        }
        REQUIRE(s->lasers.size == (i == 5 ? 1u : 2u) && s->lasers.data);
        CHECK(!s->lasers.data[s->lasers.size - 1].timed && s->lasers.data[s->lasers.size - 1].length == 128);
        if (i != 5) {
            const th11_laser *l = s->lasers.data;
            CHECK(l->track && l->timer == 7 && l->warning == 180 && l->widening == 20 && l->active == 50);
            CHECK(l->growth == 8 && l->max_length == 460 && l->target_width == 16);
            CHECK(l->timed && l->phase == phases[i] && l->width == widths[i] && l->length == 7.875f && l->x == -77 &&
                  l->y == 115);
        }
    }
}

static void check_invalid_data_and_read_recovery(test_context *test, fixture *scene, const th11_session *session,
                                                 th11_snapshot *s) {
    th11_status status;
    const float invalid = NAN, negative = -1;
    const uint32_t type = 0x494a64;
    scene->bullet[0] = 2;
    scene->game_speed = NAN;
    CHECK(th11_read_snapshot(session, s).tag == TH11_INVALID_DATA && !s->lasers.size);
    scene->game_speed = 1;
    memcpy(scene->rows[1] + 0x48, &invalid, sizeof(invalid));
    CHECK(th11_read_snapshot(session, s).tag == TH11_INVALID_DATA);
    memset(scene->rows[1] + 0x48, 0, sizeof(float));
    scene->missing = true;
    CHECK(th11_read_status(session, &status).tag == TH11_OK && !status.loaded);
    CHECK(th11_read_snapshot(session, s).tag == TH11_NOT_LOADED);
    scene->missing = false;
    scene->broken = true;
    scene->bullet[0x4b2] = 1;
    CHECK(th11_read_snapshot(session, s).tag == TH11_WIN32_ERROR);
    CHECK(!s->lasers.size && !s->bullets.size && !s->items.size && !s->enemies.size);
    scene->broken = false;
    REQUIRE(th11_read_snapshot(session, s).tag == TH11_OK && s->bullets.size == 1);
    memcpy(scene->bullet + 0x43c, (float[]){-250, 510}, 2 * sizeof(float));
    REQUIRE(th11_read_snapshot(session, s).tag == TH11_OK && s->bullets.size == 1 && s->bullets.data);
    CHECK(s->bullets.data[0].x == -250 && s->bullets.data[0].y == 510);
    memcpy(scene->bullet + 0x448, &invalid, sizeof(invalid));
    CHECK(th11_read_snapshot(session, s).tag == TH11_INVALID_DATA);
    memset(scene->bullet + 0x448, 0, sizeof(float));
    memcpy(scene->bullet + 0x45c, &negative, sizeof(negative));
    CHECK(th11_read_snapshot(session, s).tag == TH11_INVALID_DATA);
    memcpy(scene->bullet + 0x45c, &invalid, sizeof(invalid));
    CHECK(th11_read_snapshot(session, s).tag == TH11_INVALID_DATA);
    memset(scene->rows[1], 0, sizeof(type));
    CHECK(th11_read_snapshot(session, s).tag == TH11_UNSUPPORTED_LASER);
}

static void run_scene(test_context *test,
                      void (*check)(test_context *, fixture *, const th11_session *, th11_snapshot *)) {
    fixture scene = {0};
    th11_snapshot snapshot;
    const th11_session session = {.process = &scene};
    setup_scene(&scene);
    th11_snapshot_init(&snapshot);
    check(test, &scene, &session, &snapshot);
    th11_snapshot_destroy(&snapshot);
    th11_snapshot_destroy(&snapshot);
}

static void test_moving_lasers_and_storage(test_context *test) {
    run_scene(test, check_moving_lasers_and_storage);
}

static void test_timed_lasers_and_contact_modes(test_context *test) {
    run_scene(test, check_timed_lasers_and_contact_modes);
}

static void test_invalid_data_and_read_recovery(test_context *test) {
    run_scene(test, check_invalid_data_and_read_recovery);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_moving_lasers_and_storage);
    RUN_TEST(&context, test_timed_lasers_and_contact_modes);
    RUN_TEST(&context, test_invalid_data_and_read_recovery);
    return test_result(&context);
}
