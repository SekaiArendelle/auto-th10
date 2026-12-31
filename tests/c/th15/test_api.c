#include "auto_th15/auto_th15.h"
#include "test.h"

static void test_invalid_arguments(test_context *test) {
    th15_snapshot snapshot;
    th15_status status;
    th15_snapshot_init(&snapshot);
    CHECK(th15_open(NULL).tag == TH15_INVALID_ARGUMENT);
    CHECK(th15_start(NULL).tag == TH15_INVALID_SESSION);
    CHECK(th15_stop(NULL).tag == TH15_INVALID_SESSION);
    CHECK(th15_set_input(NULL, TH15_LEFT | TH15_SHOOT).tag == TH15_INVALID_SESSION);
    CHECK(th15_read_status(NULL, &status).tag == TH15_INVALID_SESSION);
    CHECK(th15_read_snapshot(NULL, &snapshot).tag == TH15_INVALID_SESSION);
    CHECK(th15_read_snapshot(NULL, NULL).tag == TH15_INVALID_ARGUMENT);
    th15_close(NULL);
    th15_snapshot_destroy(&snapshot);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_invalid_arguments);
    return test_result(&context);
}
