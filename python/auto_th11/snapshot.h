#ifndef AUTO_TH11_SNAPSHOT_H
#define AUTO_TH11_SNAPSHOT_H

#include <Python.h>
#include <stdbool.h>
#include <windows.h>

bool th11_keyboard_state(HANDLE process, bool *polling);
PyObject *th11_status(HANDLE process);
PyObject *th11_snapshot(HANDLE process);

#endif
