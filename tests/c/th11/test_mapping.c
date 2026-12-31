/* Exercise the private wire format separately from process-memory parsing. */
#include "../../../python/auto_th11/_native.c"

static bool maps_error(th11_result result, PyObject *exception) {
    bool ok = !success(result) && PyErr_ExceptionMatches(exception);
    PyErr_Clear();
    return ok;
}

#include "test.h"

static void test_snapshot_wire_format(test_context *test) {
    th11_enemy enemy = {1, 2, 40, 40, TH11_CONTACT_CIRCLE, 8, 0x80000000u, -1};
    th11_bullet bullet = {1, 2, 28, 28, -3, 4, true, 18};
    th11_item item = {4, 5, 99};
    th11_laser lasers[] = {{0, 1, 56, 360, 0, true, 3, 99, 7, 180, 20, 50, 8, 460, 16, 0, 0},
                           {1, 2, 12, 8, 1, false, 0, 101, 17, 0, 0, 0, 4, 128, 0, -2, 3}};
    const th11_snapshot sample = {.score = 42,
                                  .power = 25,
                                  .max_power = 80,
                                  .power_unit = 20,
                                  .x = 1,
                                  .y = 2,
                                  .speed = 576,
                                  .focus_speed = 256,
                                  .player_state = 4,
                                  .state_timer = 7,
                                  .invulnerability = 6,
                                  .bomb_active = 0,
                                  .normal_block = 1,
                                  .enemies = {&enemy, 1, 1},
                                  .bullets = {&bullet, 1, 1},
                                  .items = {&item, 1, 1},
                                  .lasers = {lasers, 2, 2}};
    PyObject *actual, *expected;
    actual = snapshot_value(&sample);
    expected = Py_BuildValue("(iiiiiiii(iiiii)[(iiiiiiIi)][(iiiiiiOi)][(iii)][(iiiiiiiiiiiiii)(iiiiiOiiiiiiiiii)])", 42,
                             25, 80, 20, 1, 2, 576, 256, 4, 7, 6, 0, 1, 1, 2, 40, 40, 1, 8, 0x80000000u, -1, 1, 2, 28,
                             28, -3, 4, Py_True, 18, 4, 5, 99, 0, 1, 56, 360, 0, 3, 99, 7, 180, 20, 50, 8, 460, 16, 1,
                             2, 12, 8, 1, Py_None, 101, 17, 0, 0, 0, 4, 128, 0, -2, 3);
    CHECK(actual && expected && PyObject_RichCompareBool(actual, expected, Py_EQ) == 1);
    Py_XDECREF(actual);
    Py_XDECREF(expected);
    if (PyErr_Occurred())
        PyErr_Print();
}

static void test_result_exception_mapping(test_context *test) {
    CHECK(maps_error((th11_result){.tag = TH11_NOT_LOADED}, PyExc_ReferenceError));
    CHECK(maps_error((th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = 299}, PyExc_OSError));
    CHECK(maps_error((th11_result){.tag = TH11_NO_MEMORY}, PyExc_MemoryError));
    CHECK(maps_error((th11_result){.tag = TH11_INVALID_SESSION}, PyExc_RuntimeError));
    CHECK(maps_error((th11_result){.tag = TH11_INVALID_ARGUMENT}, PyExc_ValueError));
    CHECK(maps_error((th11_result){.tag = TH11_UNSUPPORTED_LASER, .value.laser_type = 0x1234}, PyExc_RuntimeError));
}

int main(void) {
    test_context context = {0};
    Py_Initialize();
    RUN_TEST(&context, test_snapshot_wire_format);
    RUN_TEST(&context, test_result_exception_mapping);
    Py_Finalize();
    return test_result(&context);
}
