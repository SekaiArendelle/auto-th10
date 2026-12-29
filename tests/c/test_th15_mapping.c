/* Exercise TH15's private wire format without a game or process attachment. */
#include "../../python/auto_th15/_native.c"

int main(void) {
    th15_laser laser = {.x = 12,
                        .y = 15,
                        .width = 1,
                        .length = 90,
                        .angle = 0.5f,
                        .id = 17,
                        .kind = TH15_LASER_INFINITE,
                        .track = 0xb000,
                        .phase = 3,
                        .timer = 7,
                        .phase_time = 7.5f,
                        .warning = 20,
                        .widening = 30,
                        .active = 60,
                        .fade = 31,
                        .full_width = 48,
                        .raw_width = 2,
                        .clock_rate = 0.5f};
    th15_snapshot sample = {.lasers = {&laser, 1, 1}};
    PyObject *actual, *expected, *rows, *globals;
    bool ok;
    Py_Initialize();
    actual = snapshot_value(&sample);
    globals = PyDict_New();
    expected = globals ? PyRun_String("(12,15,1,90,0.5,17,1,45056,0,0,0,0,0,0,3,7,7.5,20,30,60,31,48,2,0.5)",
                                      Py_eval_input, globals, globals)
                       : NULL;
    Py_XDECREF(globals);
    rows = actual ? PyTuple_GetItem(actual, 10) : NULL;
    ok = rows && expected && PyTuple_Size(rows) == 1 &&
         PyObject_RichCompareBool(PyTuple_GetItem(rows, 0), expected, Py_EQ) == 1;
    Py_XDECREF(actual);
    Py_XDECREF(expected);
    if (PyErr_Occurred())
        PyErr_Print();
    Py_Finalize();
    return ok ? 0 : 1;
}
