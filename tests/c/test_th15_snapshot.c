#include "../../src/th15/snapshot.c"

/* Independent fixture addresses in a synthetic 32-bit address space. */
static unsigned char memory[0x1000000];
static uintptr_t fault;

bool th15_read_memory(const th15_session *session, uintptr_t address, void *out, size_t size, th15_result *failure) {
    (void)session;
    if ((fault && address <= fault && fault - address < size) || address > sizeof(memory) - size) {
        *failure = (th15_result){.tag = TH15_WIN32_ERROR, .value.win32_error = 299};
        return false;
    }
    memcpy(out, memory + address, size);
    return true;
}

#define PUT(a, v) memcpy(memory + (a), &(uint32_t){v}, 4)
#define CHECK(x) \
    do { \
        if (!(x)) \
            return __LINE__; \
    } while (0)

int main(void) {
    th15_session session = {0};
    th15_snapshot s;
    th15_status status;
    th15_result result;
    th15_bullet *allocation;
    th15_snapshot_init(&s);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_NOT_LOADED);
    PUT(0x4e9bb4, 0x1000);
    PUT(0x11ec, 1);
    PUT(0x11f4, 6);
    PUT(0x1034, 2);
    PUT(0x4e9bb8, 0x10000);
    PUT(0x4e73fc, 814);
    PUT(0x4e7794, 0x104);
    CHECK(th15_read_status(&session, &status).tag == TH15_OK && status.loaded && status.clock == 814);
    CHECK(status.menu == 1 && status.page == 6 && status.cursor == 2 && status.mode == 0x100);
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
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK);
    CHECK(s.x == -6 && s.y == 400 && s.base_radius == 2 && s.power == 102 && s.bombs == 3);
    CHECK(s.enemies.size == 1 && s.enemies.data[0].x == 94 && s.enemies.data[0].y == 197);
    CHECK(s.contacts.size == 1 && s.contacts.data[0].shape == TH15_CONTACT_CIRCLE && s.contacts.data[0].size_x == 16 &&
          s.contacts.data[0].size_y == 20 && s.contacts.data[0].x == 94);
    CHECK(!s.bomb_gate);
    PUT(0x26220, 4);
    PUT(0x10630, 1);
    PUT(0x26284, 5);
    PUT(0x4e9a68, 0x3000);
    PUT(0x4e9a8c, 0x4000);
    PUT(0x4018c, 4);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.bomb_gate);
    CHECK(s.player_state == 4 && s.state_age == 1 && s.invulnerability == 5);
    PUT(0x3024, 1);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bomb_gate);
    PUT(0x3024, 2);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bomb_gate);
    PUT(0x3024, 0);
    PUT(0x41b8, 1);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bomb_gate);
    PUT(0x41b8, 0);
    PUT(0x4018c, 0);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bomb_gate);
    PUT(0x4018c, 4);
    fault = 0x3024;
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_WIN32_ERROR && !s.player_state && !s.bomb_gate);
    fault = 0;
    PUT(0x5526c, 1);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.enemies.size && s.contacts.size == 1);
    PUT(0x5526c, 2);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.enemies.size == 1 && !s.contacts.size);
    PUT(0x5526c, 0x02000000);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.contacts.size);
    PUT(0x5526c, 0x1000);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.contacts.size == 1 &&
          s.contacts.data[0].shape == TH15_CONTACT_ORIENTED_BOX);
    PUT(0x55730, 0x427000);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.contacts.size == 1 &&
          s.contacts.data[0].shape == TH15_CONTACT_CUSTOM && !s.contacts.data[0].size_x);
    PUT(0x5521c, 1);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.contacts.size);
    CHECK(!s.items.size);
    CHECK(th15_read_snapshot_with_items(&session, &s).tag == TH15_OK);
    CHECK(s.bullets.size == 1 && s.items.size == 2);
    CHECK(s.items.data[0].x == 19 && s.items.data[0].y == 84 && s.items.data[0].kind == 2);
    CHECK(s.items.data[1].x == -20 && s.items.data[1].y == 200 && s.items.data[1].kind == 9 &&
          s.items.data[1].state == 3);
    allocation = s.bullets.data;
    CHECK(allocation->state == 2 && allocation->timer == 5 && allocation->size_x == 6 && allocation->size_y == 9);
    CHECK(allocation->x == -27 && allocation->y == 243 && allocation->dx == 1 && allocation->dy == 2);
    CHECK(!allocation->hit_test_enabled);
    PUT(0x7146c, 7);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bullets.data[0].hit_test_enabled);
    PUT(0x7146c, 8);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x153);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x202);
    PUT(0x70c8a, 1);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bullets.data[0].hit_test_enabled);
    PUT(0x70020, 0x0a);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.bullets.data[0].hit_test_enabled);
    PUT(0x5526c, 0x20);
    PUT(0x70c8a, 3);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.enemies.size && !s.bullets.size);
    PUT(0x70c8a, 1);
    PUT(0x70020, 2);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && allocation == s.bullets.data &&
          s.bullets.data[0].size_x == 4);
    CHECK(s.bullets.data[0].hit_test_enabled);
    fault = 0x90c74 + 4695 * 0xc88;
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && !s.items.size);
    CHECK(th15_read_snapshot_with_items(&session, &s).tag == TH15_WIN32_ERROR && !s.items.size && !s.bullets.size);
    fault = 0x71438;
    result = th15_read_snapshot(&session, &s);
    CHECK(result.tag == TH15_WIN32_ERROR && result.value.win32_error == 299 && !s.bullets.size && !s.power);
    fault = 0;
    PUT(0x70014, 0x70010);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_INVALID_DATA);
    PUT(0x70014, 0);
    PUT(0x80014, 0xa000);
    PUT(0xa000, 0x4cc964);
    PUT(0xa004, 0x8000c);
    PUT(0xa008, 0xb000);
    PUT(0xa080, 17);
    const float angle = 1.57079632679f;
    memcpy(memory + 0xa054, (float[]){10, 20, 0, 0, 0, 0, angle, 100, 40}, 36);
    PUT(0xb000, 0x4cc8f8);
    PUT(0xb004, 0xa000);
    PUT(0xb008, 0xc000);
    PUT(0xb010, 2);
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
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.lasers.size == 4);
    th15_laser *laser = s.lasers.data;
    CHECK(laser[0].kind == TH15_LASER_LINE && laser[0].id == 17 && laser[0].angle == angle &&
          fabsf(laser[0].x - 10) < 0.001f && laser[0].y == 30 && laser[0].width == 12 && laser[0].length == 80);
    CHECK(laser[1].kind == TH15_LASER_INFINITE && laser[1].x == 12 && laser[1].y == 15 && laser[1].width == 14 &&
          laser[1].length == 90);
    CHECK(laser[2].kind == TH15_LASER_CURVE && laser[2].id == 34 && laser[2].x == 16 && laser[2].width == 10 &&
          laser[2].length == 12);
    CHECK(laser[3].kind == TH15_LASER_CURVE && laser[3].id == 34 && laser[3].angle == angle && laser[3].y == 30);
    PUT(0xa608, 2);
    PUT(0xb010, 3);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.lasers.size == 3 && s.lasers.data == laser);
    CHECK(laser[0].length == 100 && laser[0].x == 10 && laser[0].y == 20);
    fault = 0xe040;
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_WIN32_ERROR && !s.lasers.size && !s.bullets.size);
    fault = 0;
    PUT(0xc5f4, 4097);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_INVALID_DATA && !s.lasers.size);
    PUT(0xc000, 0x4cc88c);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_OK && s.lasers.size == 1);
    PUT(0xc008, 0xc000);
    CHECK(th15_read_snapshot(&session, &s).tag == TH15_INVALID_DATA && !s.lasers.size);
    th15_snapshot_destroy(&s);
    th15_snapshot_destroy(&s);
    return 0;
}
