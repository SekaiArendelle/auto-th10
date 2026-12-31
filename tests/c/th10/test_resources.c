/* Exercise the private reader against a byte image, without opening the game.
 * Keep the fixture independent of the reader's offsets and slot count. */
#include "../../../src/th10/snapshot.c"

#include <stdio.h>
#include <string.h>

enum {
    MANAGER_BYTES = 0x14 + 2198 * 0x3F0
};

typedef struct reader_fixture {
    unsigned char image[MANAGER_BYTES];
    size_t next_reads;
    bool lasers;
} reader_fixture;

/* Synthetic addresses below are fixture coordinates, not game addresses. */
bool th10_read_memory(th10_session *session, uintptr_t address, void *output, size_t size, th10_read_failure *failure) {
    const uint32_t base = 1;
    reader_fixture *fixture = session->process;
    const unsigned char *manager = fixture->image;
    uintptr_t offset = address - base;
    uint32_t value = 0;

    (void)failure;
    if (address == TH10_RESOURCE_MANAGER_ADDRESS || address == TH10_ENEMY_MANAGER_ADDRESS ||
        address == TH10_LASER_MANAGER_ADDRESS || address == TH10_STAGE_BASE_ADDRESS) {
        value = base;
    }
    else if (address == TH10_BULLET_MANAGER_ADDRESS) {
        value = 0x10000000;
    }
    else if (address == TH10_SCORE_ADDRESS || address == TH10_POWER_ADDRESS || address == TH10_LIVES_ADDRESS ||
             address == TH10_DIALOGUE_MANAGER_ADDRESS) {
        value = 0;
    }
    else if (address >= 0x10000000 && address < 0x11000000) {
        memset(output, 0, size);
        return true;
    }
    else {
        if (address >= 0x10001 && address < 0x10001 + 4097 * 0x50 &&
            (address - 0x10001) % 0x50 == (fixture->lasers ? 8u : 4u)) {
            ++fixture->next_reads;
        }
        if (offset >= MANAGER_BYTES || size > MANAGER_BYTES - offset) {
            return false;
        }
        memcpy(output, manager + offset, size);
        return true;
    }
    if (size > sizeof(value)) {
        return false;
    }
    memcpy(output, &value, size);
    return true;
}

#include "test.h"

static void test_array_growth(test_context *test) {
    th10_resource_array drops = {0};
    size_t capacity = 42;
    void *unexpected;
    for (size_t i = 0; i < 33; ++i) {
        if (!append_resource(&drops, (th10_resource){.x = (float)i})) {
            CHECK(false);
            free(drops.data);
            return;
        }
    }
    CHECK(drops.size == 33 && drops.capacity >= drops.size && drops.data[0].x == 0.0f && drops.data[16].x == 16.0f &&
          drops.data[32].x == 32.0f);
    free(drops.data);
    /* Reject overflow before allocating and leave the output untouched. */
    CHECK(snapshot_next_capacity(SIZE_MAX) == SIZE_MAX);
    unexpected = snapshot_grow_array(NULL, SIZE_MAX, 1, &capacity);
    CHECK(unexpected == NULL);
    free(unexpected);
    unexpected = snapshot_grow_array(NULL, 16, SIZE_MAX, &capacity);
    CHECK(unexpected == NULL);
    free(unexpected);
    CHECK(capacity == 42);
}

static void put_word(reader_fixture *fixture, size_t offset, uint32_t value) {
    memcpy(fixture->image + offset, &value, sizeof(value));
}

static void make_list(reader_fixture *fixture, bool lasers, bool hidden, size_t count, bool cycle) {
    memset(fixture, 0, sizeof(*fixture));
    fixture->lasers = lasers;
    put_word(fixture, lasers ? 0x18 : 0x58, count ? 0x10001 : 0);
    put_word(fixture, 0x90000 + 0x103C + 0x1444, hidden ? 0x52 : 0);
    for (size_t i = 0; i < count; ++i) {
        size_t offset = 0x10000 + i * 0x50;
        uint32_t next = i + 1 < count ? (uint32_t)(offset + 0x51) : cycle ? 0x10001 : 0;
        const float rectangle[] = {12.0f, 24.0f};

        put_word(fixture, offset, 0x90001);
        put_word(fixture, offset + (lasers ? 8 : 4), next);
        if (lasers) {
            memcpy(fixture->image + offset + 0x24, rectangle, sizeof(rectangle));
        }
    }
}

static void check_linked_lists(test_context *test, reader_fixture *fixture) {
    const struct {
        size_t count;
        bool cycle;
    } cases[] = {{0, false}, {3, false}, {1, true}, {3, true}, {4096, false}, {4097, false}};

    th10_session session = {.process = fixture};
    th10_snapshot snapshot;

    /* These values are an append-only ABI contract. */
    CHECK(TH10_SNAPSHOT_SUCCESS == 0 && TH10_SNAPSHOT_INVALID_ARGUMENT == 1 && TH10_SNAPSHOT_NOT_IN_GAME == 2 &&
          TH10_SNAPSHOT_READ_FAILED == 3 && TH10_SNAPSHOT_ALLOCATION_FAILED == 4 &&
          TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED == 5);
    th10_snapshot_init(&snapshot);
    for (size_t kind = 0; kind < 3; ++kind) {
        bool lasers = kind == 0;
        bool hidden = kind == 2;
        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
            size_t count = cases[c].count;
            bool failed = cases[c].cycle || count > 4096;
            size_t visited = failed ? 4096 : count;
            size_t expected_size = hidden ? 0 : visited;
            th10_snapshot_result result;
            void *storage;
            size_t capacity;

            make_list(fixture, lasers, hidden, count, cases[c].cycle);
            result = th10_read_snapshot(&session, &snapshot);
            CHECK(fixture->next_reads == visited &&
                  (lasers ? snapshot.enemy_lasers.size : snapshot.enemies.size) == expected_size);
            if (failed) {
                uintptr_t unread = cases[c].cycle ? 0x10001 + (4096 % count) * 0x50 : 0x10001 + 4096 * 0x50;
                CHECK(result.tag == TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED &&
                      result.value.list_limit_exceeded.array ==
                          (lasers ? TH10_SNAPSHOT_ENEMY_LASERS : TH10_SNAPSHOT_ENEMIES) &&
                      result.value.list_limit_exceeded.limit == 4096 &&
                      result.value.list_limit_exceeded.unread_node == unread);
            }
            else {
                CHECK(result.tag == TH10_SNAPSHOT_SUCCESS);
                if (lasers && count != 0) {
                    CHECK(snapshot.enemy_lasers.size >= count && snapshot.enemy_lasers.data &&
                          snapshot.enemy_lasers.data[count - 1].x == 12.0f &&
                          snapshot.enemy_lasers.data[count - 1].y == 24.0f);
                }
            }
            storage = lasers ? (void *)snapshot.enemy_lasers.data : (void *)snapshot.enemies.data;
            capacity = lasers ? snapshot.enemy_lasers.capacity : snapshot.enemies.capacity;
            th10_snapshot_clear(&snapshot);
            CHECK(snapshot.enemies.size == 0 && snapshot.enemy_lasers.size == 0 &&
                  (lasers ? (void *)snapshot.enemy_lasers.data : (void *)snapshot.enemies.data) == storage &&
                  (lasers ? snapshot.enemy_lasers.capacity : snapshot.enemies.capacity) == capacity);
            /* Repair the list and reuse retained storage after every failure. */
            make_list(fixture, lasers, false, 2, false);
            result = th10_read_snapshot(&session, &snapshot);
            CHECK(result.tag == TH10_SNAPSHOT_SUCCESS && fixture->next_reads == 2 &&
                  (lasers ? snapshot.enemy_lasers.size : snapshot.enemies.size) == 2);
        }
    }
    th10_snapshot_destroy(&snapshot);
    th10_snapshot_destroy(&snapshot);
    CHECK(snapshot.enemies.data == NULL && snapshot.enemies.capacity == 0 && snapshot.enemy_lasers.data == NULL &&
          snapshot.enemy_lasers.capacity == 0);
    memset(fixture, 0, sizeof(*fixture));
}

static void test_linked_list_limits_and_reuse(test_context *test) {
    reader_fixture *fixture = calloc(1, sizeof(*fixture));
    REQUIRE(fixture);
    check_linked_lists(test, fixture);
    free(fixture);
}

static void test_resource_pool_boundaries(test_context *test) {
    reader_fixture *fixture = calloc(1, sizeof(*fixture));
    unsigned char *manager = fixture == NULL ? NULL : fixture->image;
    th10_session session = {.process = fixture};
    th10_snapshot snapshot;
    th10_snapshot_result result;
    const uint32_t inactive[] = {0, 4, 4};
    const uint32_t alternate[] = {1, 10, 1};
    const uint32_t cancel[] = {5, 8, 8};
    const float position[] = {-33.5f, 72.0f};

    REQUIRE(manager);
    memcpy(manager + 0x3F0, inactive, sizeof(inactive));
    memcpy(manager + 0x3F0 + 0x3F0, alternate, sizeof(alternate));
    memcpy(manager + 0x3F0 + 0x3C0, position, sizeof(position));
    memcpy(manager + MANAGER_BYTES - 0x14, cancel, sizeof(cancel));

    th10_snapshot_init(&snapshot);
    result = read_resources(&session, &snapshot);
    CHECK(result.tag == TH10_SNAPSHOT_SUCCESS && snapshot.resources.size == 2 &&
          snapshot.resources.data[0].x == position[0] && snapshot.resources.data[0].y == position[1] &&
          snapshot.resources.data[0].kind == TH10_RESOURCE_SMALL_POWER_ALT &&
          snapshot.resources.data[1].kind == TH10_RESOURCE_CANCEL);
    th10_snapshot_destroy(&snapshot);
    free(fixture);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_array_growth);
    RUN_TEST(&context, test_linked_list_limits_and_reuse);
    RUN_TEST(&context, test_resource_pool_boundaries);
    return test_result(&context);
}
