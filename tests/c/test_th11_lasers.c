#include "../../python/auto_th11/snapshot.h"
#include <stdint.h>
#include <string.h>

/* Model the 32-bit list independently of the host pointer size. */
typedef struct {
    unsigned char rows[2][96];
} fixture;

static BOOL fixture_read(HANDLE process, LPCVOID address, LPVOID out, SIZE_T size, SIZE_T *used) {
    const fixture *scene = process;
    const uint32_t manager = 0x1000, first = 0x2000;
    uintptr_t at = (uintptr_t)address;
    (void)used;
    if (at == 0x4a8e94 && size == 4)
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
    expected = Py_BuildValue("[(fffff)(fffff)]", -77., 115., 12., 7.875, 3.125, -77., 115., 16., 128., 0.);
    ok = list && expected && lasers(&scene, list) && PyObject_RichCompareBool(list, expected, Py_EQ) == 1;
    /* A fading timed beam must not hide the moving beam after it. */
    memcpy(scene.rows[0], &timed, sizeof(timed));
    for (size_t i = 0; ok && i < sizeof(phases) / sizeof(phases[0]); ++i) {
        memcpy(scene.rows[0] + 0x0c, &phases[i], sizeof(phases[i]));
        memcpy(scene.rows[0] + 0x5c, &widths[i], sizeof(widths[i]));
        Py_CLEAR(list);
        Py_CLEAR(expected);
        list = PyList_New(0);
        expected = phases[i] == 5 ? Py_BuildValue("[(fffff)]", -77., 115., 16., 128., 0.)
                                  : Py_BuildValue("[(fffff)(fffff)]", -77., 115., projected[i], 7.875, 3.125, -77.,
                                                  115., 16., 128., 0.);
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
