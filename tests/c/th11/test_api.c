#include "auto_th11/auto_th11.h"
#include "test.h"

static void test_invalid_arguments(test_context *test) {
    th11_snapshot snapshot;
    th11_status status;
    th11_snapshot_init(&snapshot);
    CHECK(th11_open(NULL).tag == TH11_INVALID_ARGUMENT);
    CHECK(th11_start(NULL).tag == TH11_INVALID_SESSION);
    CHECK(th11_stop(NULL).tag == TH11_INVALID_SESSION);
    CHECK(th11_set_input(NULL, TH11_LEFT | TH11_SHOOT).tag == TH11_INVALID_SESSION);
    CHECK(th11_read_status(NULL, &status).tag == TH11_INVALID_SESSION);
    CHECK(th11_read_snapshot(NULL, &snapshot).tag == TH11_INVALID_SESSION);
    CHECK(th11_read_snapshot(NULL, NULL).tag == TH11_INVALID_ARGUMENT);
    th11_close(NULL);
    th11_snapshot_destroy(&snapshot);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_invalid_arguments);
    return test_result(&context);
}
