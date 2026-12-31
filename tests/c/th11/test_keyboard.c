#include "../../../src/th11/keyboard.h"
#include "test.h"
#include <string.h>

static void test_queue_permissions(test_context *test) {
    const DWORD owner = 10, game = 20, other = 30;
    CHECK(queue_allowed(owner, game, other, false));
    CHECK(queue_allowed(owner, game, game, true));
    CHECK(queue_allowed(owner, game, 0, false));
    CHECK(!queue_allowed(owner, game, game, false));
    CHECK(!queue_allowed(owner, game, owner, false));
    CHECK(!queue_allowed(owner, owner, other, false));
}

static void test_action_preserves_unrelated_keys(test_context *test) {
    BYTE keys[256] = {0};
    BYTE expected[256] = {0};
    keys[VK_MENU] = 0x80;
    keys[VK_TAB] = 0x80;
    keys[VK_CAPITAL] = 1;
    keys['Z'] = 1;
    memcpy(expected, keys, sizeof(keys));
    keys[VK_RIGHT] = 0x80;
    apply_action(keys, 0x31); /* Left, shoot, focus replace a previous Right. */
    CHECK(keys[VK_LEFT] == 0x80 && !keys[VK_RIGHT] && keys['Z'] == 0x81 && keys[VK_SHIFT] == 0x80);
    apply_action(keys, 0);
    CHECK(memcmp(keys, expected, sizeof(keys)) == 0);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_queue_permissions);
    RUN_TEST(&context, test_action_preserves_unrelated_keys);
    return test_result(&context);
}
