#include "../../python/auto_th11/snapshot.h"
#include <stdint.h>
#include <string.h>

/* Model the 32-bit list independently of the host pointer size. */
typedef struct {
    unsigned char rows[2][96];
    unsigned char enemy[0x2678];
} fixture;

static BOOL fixture_read(HANDLE process, LPCVOID address, LPVOID out, SIZE_T size, SIZE_T *used) {
    const fixture *scene = process;
    const uint32_t manager = 0x1000, first = 0x2000;
    uintptr_t at = (uintptr_t)address;
    (void)used;
    if (at == 0x4a8d7c && size == 4)
        memcpy(out, &manager, size);
    else if (at == manager + 0x68 && size == 4)
        memcpy(out, &first, size);
    else if (at == first && size == 8) {
        const uint32_t links[] = {0x5000, 0};
        memcpy(out, links, size);
    }
    else if (at >= 0x5000 && at < 0x5000 + sizeof(scene->enemy) && size <= sizeof(scene->enemy) - (at - 0x5000))
        memcpy(out, scene->enemy + (at - 0x5000), size);
    else if (at == 0x4a8e94 && size == 4)
        memcpy(out, &manager, size);
    else if (at == manager + 0x18 && size == 4)
        memcpy(out, &first, size);
    else if ((at == first || at == 0x3000) && size == sizeof(scene->rows[0]))
        memcpy(out, scene->rows[at != first], size);
    else {
        SetLastError(ERROR_INVALID_ADDRESS);
        return FALSE;
    }
    return TRUE;
}

#define ReadProcessMemory fixture_read
#include "../../python/auto_th11/snapshot.c"
#undef ReadProcessMemory

static bool check_contacts(fixture *scene) {
    const float sizes[] = {40, 40, 16, 16};
    const uint32_t flags[] = {0, 2, 0x400000, 0, 0, 0x20};
    const int timers[] = {-1, 0, 0, 1, 0, 0};
    const uint32_t callbacks[] = {0, 0, 0, 0, 1, 0};
    PyObject *rows = PyList_New(0);
    PyObject *expected = Py_BuildValue("[(iiiii)(iiiiO)(iiiiO)(iiiiO)(iiii)]", 0, 0, 40, 40, 8, 0, 0, 40, 40, Py_None,
                                       0, 0, 40, 40, Py_None, 0, 0, 40, 40, Py_None, 0, 0, 40, 40);
    bool ok = rows && expected;
    memcpy(scene->enemy + 0x110c, sizes, sizeof(sizes));
    for (size_t i = 0; ok && i < sizeof(flags) / sizeof(flags[0]); ++i) {
        memcpy(scene->enemy + 0x25bc, flags + i, sizeof(flags[i]));
        memcpy(scene->enemy + 0x25ac, timers + i, sizeof(timers[i]));
        memcpy(scene->enemy + 0x2674, callbacks + i, sizeof(callbacks[i]));
        ok = enemies(scene, rows);
    }
    ok = ok && PyObject_RichCompareBool(rows, expected, Py_EQ) == 1;
    Py_XDECREF(rows);
    Py_XDECREF(expected);
    return ok;
}

static bool check_bullets(void) {
    unsigned char slot[0x910] = {0};
    const unsigned char flags[] = {0, 8, 10, 2, 0x12};
    const float size[] = {14, 6};
    PyObject *rows = PyList_New(0);
    PyObject *expected =
        Py_BuildValue("[(iiiiiiO)(iiiiiiO)]", 0, 0, 14, 6, 0, 0, Py_False, 0, 0, 28, 28, 0, 0, Py_True);
    bool ok = rows && expected;
    memcpy(slot + 0x45c, size, sizeof(size));
    slot[0x4b2] = 1;
    for (size_t i = 0; ok && i < sizeof(flags); ++i) {
        slot[0] = flags[i];
        ok = projectile(rows, slot);
    }
    slot[0x4b2] = 3;
    ok = ok && projectile(rows, slot) && PyObject_RichCompareBool(rows, expected, Py_EQ) == 1;
    Py_XDECREF(rows);
    Py_XDECREF(expected);
    return ok;
}

int main(void) {
    fixture scene = {0};
    const uint32_t type = 0x494a64, timed = 0x494abc, next = 0x3000;
    const uint32_t phases[] = {3, 4, 2, 2, 2, 5};
    const float widths[] = {2, 8, 16, 32, 56, 8};
    /* A 56-wide timed beam hits 16 units to either side, not 14. */
    const float projected[] = {2, 8, 16, 32, 64, 8};
    const float offscreen[] = {-250, 510}, stationary[] = {0, 0}, invalid[] = {0, NAN};
    const float origin[] = {-77, 115};
    const float geometry[][3] = {{3.125f, 7.875f, 12}, {0, 128, 16}};
    PyObject *list, *expected;
    bool ok;
    for (int i = 0; i < 2; ++i) {
        memcpy(scene.rows[i], &type, sizeof(type));
        memcpy(scene.rows[i] + 0x3c, origin, sizeof(origin));
        memcpy(scene.rows[i] + 0x54, geometry[i], sizeof(geometry[i]));
    }
    memcpy(scene.rows[0] + 8, &next, sizeof(next));
    Py_Initialize();
    list = PyList_New(0);
    expected =
        Py_BuildValue("[(fffffO)(fffffO)]", -77., 115., 12., 7.875, 3.125, Py_True, -77., 115., 16., 128., 0., Py_True);
    ok = list && expected && check_bullets() && check_contacts(&scene) && lasers(&scene, list) &&
         PyObject_RichCompareBool(list, expected, Py_EQ) == 1;
    /* A fading timed beam must not hide the moving beam after it. */
    memcpy(scene.rows[0], &timed, sizeof(timed));
    for (size_t i = 0; ok && i < sizeof(phases) / sizeof(phases[0]); ++i) {
        memcpy(scene.rows[0] + 0x0c, &phases[i], sizeof(phases[i]));
        memcpy(scene.rows[0] + 0x5c, &widths[i], sizeof(widths[i]));
        Py_CLEAR(list);
        Py_CLEAR(expected);
        list = PyList_New(0);
        expected = phases[i] == 5
                       ? Py_BuildValue("[(fffffO)]", -77., 115., 16., 128., 0., Py_True)
                       : Py_BuildValue("[(fffffO)(fffffO)]", -77., 115., projected[i], 7.875, 3.125,
                                       phases[i] == 3 ? Py_False : Py_True, -77., 115., 16., 128., 0., Py_True);
        ok = list && expected && lasers(&scene, list) && PyObject_RichCompareBool(list, expected, Py_EQ) == 1;
    }
    ok = ok && valid_pair(offscreen, "position") && valid_pair(stationary, "velocity") &&
         !valid_pair(invalid, "velocity") && PyErr_ExceptionMatches(PyExc_RuntimeError);
    if (ok)
        PyErr_Clear();
    ok = ok && !valid_size(offscreen, "size") && PyErr_ExceptionMatches(PyExc_RuntimeError);
    if (ok)
        PyErr_Clear();
    memset(scene.rows[1], 0, sizeof(type));
    ok = ok && !lasers(&scene, list) && PyErr_ExceptionMatches(PyExc_RuntimeError);
    if (ok)
        PyErr_Clear();
    else if (PyErr_Occurred())
        PyErr_Print();
    Py_XDECREF(expected);
    Py_XDECREF(list);
    Py_Finalize();
    return ok ? 0 : 1;
}
