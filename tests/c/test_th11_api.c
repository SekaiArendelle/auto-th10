#include "auto_th11/auto_th11.h"

int main(void) {
    th11_snapshot snapshot;
    th11_status status;
    bool ok;
    th11_snapshot_init(&snapshot);
    ok = th11_open(NULL).tag == TH11_INVALID_ARGUMENT && th11_start(NULL).tag == TH11_INVALID_SESSION &&
         th11_stop(NULL).tag == TH11_INVALID_SESSION &&
         th11_set_input(NULL, TH11_LEFT | TH11_SHOOT).tag == TH11_INVALID_SESSION &&
         th11_read_status(NULL, &status).tag == TH11_INVALID_SESSION &&
         th11_read_snapshot(NULL, &snapshot).tag == TH11_INVALID_SESSION &&
         th11_read_snapshot(NULL, NULL).tag == TH11_INVALID_ARGUMENT;
    th11_close(NULL);
    th11_snapshot_destroy(&snapshot);
    return ok ? 0 : 1;
}
