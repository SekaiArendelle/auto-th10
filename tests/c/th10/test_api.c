#include "auto_th10/auto_th10.h"
#include "test.h"

#include <stdlib.h>

static void test_invalid_arguments(test_context *test) {
    th10_state state = th10_read_state(NULL);
    th10_snapshot_result snapshot_result = th10_read_snapshot(NULL, NULL);
    th10_input_result input_result = th10_set_input(NULL, TH10_ACTION_NONE);
    th10_input_result enable_input_result = th10_enable_background_input(NULL);
    th10_input_result disable_input_result = th10_disable_background_input(NULL);
    th10_close_result close_result = th10_close(NULL);
    th10_frames_result frames_result = th10_read_stage_frames(NULL);
    th10_screen_result screen_result = th10_read_screen(NULL);
    th10_write_result write_result = th10_write_screen_cursor(NULL, 0);
    CHECK(snapshot_result.tag == TH10_SNAPSHOT_INVALID_ARGUMENT);
    CHECK(input_result.tag == TH10_INPUT_INVALID_SESSION);
    CHECK(enable_input_result.tag == TH10_INPUT_INVALID_SESSION);
    CHECK(disable_input_result.tag == TH10_INPUT_INVALID_SESSION);
    CHECK(close_result.tag == TH10_CLOSE_INVALID_SESSION);
    CHECK(th10_focus(NULL).tag == TH10_FOCUS_INVALID_SESSION);
    CHECK(th10_capture(NULL, L"shot.bmp").tag == TH10_CAPTURE_INVALID_ARGUMENT);
    CHECK(frames_result.tag == TH10_FRAMES_INVALID_SESSION);
    CHECK(screen_result.tag == TH10_SCREEN_INVALID_SESSION);
    CHECK(write_result.tag == TH10_WRITE_INVALID_SESSION);
    CHECK(th10_read_scene(NULL) == TH10_SCENE_UNKNOWN);
    CHECK(state == TH10_STATE_UNKNOWN);
}

static void test_snapshot_lifetime(test_context *test) {
    th10_snapshot snapshot;
    th10_snapshot_init(&snapshot);
    CHECK(snapshot.enemies.data == NULL);
    CHECK(snapshot.enemies.size == 0);
    CHECK(snapshot.enemies.capacity == 0);
    snapshot.enemies.data = malloc(8 * sizeof(*snapshot.enemies.data));
    CHECK(snapshot.enemies.data != NULL);
    snapshot.enemies.size = 3;
    snapshot.enemies.capacity = 8;
    snapshot.resources.data = malloc(2 * sizeof(*snapshot.resources.data));
    CHECK(snapshot.resources.data != NULL);
    snapshot.resources.size = 2;
    snapshot.resources.capacity = 2;
    th10_snapshot_clear(&snapshot);
    CHECK(snapshot.resources.data != NULL);
    CHECK(snapshot.resources.size == 0);
    CHECK(snapshot.resources.capacity == 2);
    CHECK(snapshot.enemies.data != NULL);
    CHECK(snapshot.enemies.size == 0);
    CHECK(snapshot.enemies.capacity == 8);
    th10_snapshot_destroy(&snapshot);
    CHECK(snapshot.enemies.data == NULL);
    CHECK(snapshot.enemies.capacity == 0);
    CHECK(snapshot.resources.data == NULL);
    CHECK(snapshot.resources.capacity == 0);
    th10_snapshot_destroy(&snapshot);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_invalid_arguments);
    RUN_TEST(&context, test_snapshot_lifetime);
    return test_result(&context);
}
