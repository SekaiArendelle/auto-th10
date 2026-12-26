/* Exercise the private reader against a byte image, without opening the game.
 * Keep the fixture independent of the reader's offsets and slot count. */
#include "../../src/th10/snapshot.c"

#include <stdio.h>
#include <string.h>

enum {
    MANAGER_BYTES = 0x14 + 2198 * 0x3F0
};

bool th10_read_memory(th10_session *session, uintptr_t address, void *output, size_t size, th10_read_failure *failure) {
    const uint32_t base = 1;
    const unsigned char *manager = session->process;
    uintptr_t offset = address - base;

    (void)failure;
    if (address == TH10_RESOURCE_MANAGER_ADDRESS && size == sizeof(base)) {
        memcpy(output, &base, size);
        return true;
    }
    if (offset >= MANAGER_BYTES || size > MANAGER_BYTES - offset) {
        return false;
    }
    memcpy(output, manager + offset, size);
    return true;
}

static bool check_array_growth(void) {
    th10_resource_array drops = {0};
    size_t capacity = 42;
    bool ok = true;

    for (size_t i = 0; i < 33; ++i) {
        if (!append_resource(&drops, (th10_resource){.x = (float)i})) {
            ok = false;
            break;
        }
    }
    ok = ok && drops.size == 33 && drops.capacity >= drops.size && drops.data[0].x == 0.0f &&
         drops.data[16].x == 16.0f && drops.data[32].x == 32.0f;
    free(drops.data);

    /* Reject overflow before allocating and leave the output untouched. */
    return ok && snapshot_next_capacity(SIZE_MAX) == SIZE_MAX &&
           snapshot_grow_array(NULL, SIZE_MAX, 1, &capacity) == NULL &&
           snapshot_grow_array(NULL, 16, SIZE_MAX, &capacity) == NULL && capacity == 42;
}

int main(void) {
    unsigned char *manager = calloc(1, MANAGER_BYTES);
    th10_session session = {.process = manager};
    th10_snapshot snapshot;
    th10_snapshot_result result;
    const uint32_t inactive[] = {0, 4, 4};
    const uint32_t alternate[] = {1, 10, 1};
    const uint32_t cancel[] = {5, 8, 8};
    const float position[] = {-33.5f, 72.0f};
    bool ok;

    if (manager == NULL) {
        return 1;
    }
    if (!check_array_growth()) {
        fputs("Snapshot array growth or overflow handling failed\n", stderr);
        free(manager);
        return 1;
    }
    memcpy(manager + 0x3F0, inactive, sizeof(inactive));
    memcpy(manager + 0x3F0 + 0x3F0, alternate, sizeof(alternate));
    memcpy(manager + 0x3F0 + 0x3C0, position, sizeof(position));
    memcpy(manager + MANAGER_BYTES - 0x14, cancel, sizeof(cancel));

    th10_snapshot_init(&snapshot);
    result = read_resources(&session, &snapshot);
    ok = result.tag == TH10_SNAPSHOT_SUCCESS && snapshot.resources.size == 2 &&
         snapshot.resources.data[0].x == position[0] && snapshot.resources.data[0].y == position[1] &&
         snapshot.resources.data[0].kind == TH10_RESOURCE_SMALL_POWER_ALT &&
         snapshot.resources.data[1].kind == TH10_RESOURCE_CANCEL;
    th10_snapshot_destroy(&snapshot);
    free(manager);
    if (!ok) {
        fputs("Expected alternate power in slot 1 and cancel in slot 2197\n", stderr);
    }
    return ok ? 0 : 1;
}
