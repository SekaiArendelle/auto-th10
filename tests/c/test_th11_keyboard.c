#include "../../python/auto_th11/keyboard.h"
#include <string.h>

int main(void) {
    BYTE keys[256] = {0};
    BYTE expected[256] = {0};
    const DWORD owner = 10, game = 20, other = 30;

    if (!queue_allowed(owner, game, other, false) || !queue_allowed(owner, game, game, true) ||
        !queue_allowed(owner, game, 0, false) || queue_allowed(owner, game, game, false) ||
        queue_allowed(owner, game, owner, false) || queue_allowed(owner, owner, other, false)) {
        return 1;
    }
    keys[VK_MENU] = 0x80;
    keys[VK_TAB] = 0x80;
    keys[VK_CAPITAL] = 1;
    keys['Z'] = 1;
    memcpy(expected, keys, sizeof(keys));
    keys[VK_RIGHT] = 0x80;
    apply_action(keys, 0x31); /* Left, shoot, focus replace a previous Right. */
    if (keys[VK_LEFT] != 0x80 || keys[VK_RIGHT] || keys['Z'] != 0x81 || keys[VK_SHIFT] != 0x80) {
        return 2;
    }
    apply_action(keys, 0);
    return memcmp(keys, expected, sizeof(keys)) ? 3 : 0;
}
