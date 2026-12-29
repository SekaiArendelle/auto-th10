#include "auto_th15/auto_th15.h"

int main(void) {
    th15_snapshot snapshot;
    th15_status status;
    bool ok;
    th15_snapshot_init(&snapshot);
    ok = th15_open(NULL).tag == TH15_INVALID_ARGUMENT && th15_start(NULL).tag == TH15_INVALID_SESSION &&
         th15_stop(NULL).tag == TH15_INVALID_SESSION &&
         th15_set_input(NULL, TH15_LEFT | TH15_SHOOT).tag == TH15_INVALID_SESSION &&
         th15_read_status(NULL, &status).tag == TH15_INVALID_SESSION &&
         th15_read_snapshot(NULL, &snapshot).tag == TH15_INVALID_SESSION &&
         th15_read_snapshot(NULL, NULL).tag == TH15_INVALID_ARGUMENT;
    th15_close(NULL);
    th15_snapshot_destroy(&snapshot);
    return ok ? 0 : 1;
}
