#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "auto_th11/auto_th11.h"

typedef struct {
    PyObject_HEAD th11_session *session;
    th11_snapshot snapshot;
} py_th11_session;

static bool success(th11_result result) {
    switch (result.tag) {
    case TH11_OK:
        return true;
    case TH11_INVALID_ARGUMENT:
        PyErr_SetString(PyExc_ValueError, "Unsupported Action mask");
        break;
    case TH11_INVALID_SESSION:
        PyErr_SetString(PyExc_RuntimeError, "Session is closed");
        break;
    case TH11_NO_MEMORY:
        PyErr_NoMemory();
        break;
    case TH11_NOT_FOUND:
        PyErr_SetString(PyExc_RuntimeError, "No accessible th11.exe window with supported SHA-256");
        break;
    case TH11_WIN32_ERROR:
        PyErr_SetFromWindowsErr((int)result.value.win32_error);
        break;
    case TH11_NOT_LOADED:
        PyErr_SetString(PyExc_ReferenceError, "TH11 is not in a loaded stage");
        break;
    case TH11_UNSUPPORTED_LASER:
        PyErr_Format(PyExc_RuntimeError, "Unsupported TH11 laser type: 0x%x", result.value.laser_type);
        break;
    case TH11_INVALID_DATA:
    case TH11_INPUT_UNAVAILABLE:
        PyErr_SetString(PyExc_RuntimeError, result.value.message);
        break;
    case TH11_DETACH_FAILED:
        PyErr_SetString(PyExc_RuntimeError, "Failed to detach TH11 input");
        break;
    }
    return false;
}

static PyObject *session_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    py_th11_session *self;
    if (PyTuple_GET_SIZE(args) || (kwargs && PyDict_Size(kwargs)))
        return PyErr_Format(PyExc_TypeError, "Session() takes no arguments");
    self = (py_th11_session *)type->tp_alloc(type, 0);
    if (!self)
        return NULL;
    th11_snapshot_init(&self->snapshot);
    if (!success(th11_open(&self->session))) {
        Py_DECREF(self);
        return NULL;
    }
    return (PyObject *)self;
}

static void dispose(py_th11_session *self) {
    th11_snapshot_destroy(&self->snapshot);
    th11_close(self->session);
    self->session = NULL;
}

static void session_dealloc(py_th11_session *self) {
    PyTypeObject *type = Py_TYPE(self);
    dispose(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyObject *session_close(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (self->session && !success(th11_stop(self->session)))
        return NULL;
    dispose(self);
    Py_RETURN_NONE;
}

static PyObject *session_start(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th11_start(self->session)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_stop(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th11_stop(self->session)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_set_input(py_th11_session *self, PyObject *argument) {
    long mask;
    if (!self->session)
        return PyErr_Format(PyExc_RuntimeError, "Session is closed");
    mask = PyLong_AsLong(argument);
    if (mask == -1 && PyErr_Occurred())
        return NULL;
    if (!success(th11_set_input(self->session, (unsigned)mask)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_status(py_th11_session *self, PyObject *ignored) {
    th11_status state;
    (void)ignored;
    if (!success(th11_read_status(self->session, &state)))
        return NULL;
    if (!state.loaded)
        return Py_BuildValue("(iOiiiO)", state.clock, Py_None, 0, state.lives, state.stage,
                             state.cleared ? Py_True : Py_False);
    return Py_BuildValue("(iiiiiO)", state.clock, state.menu, state.cursor, state.lives, state.stage,
                         state.cleared ? Py_True : Py_False);
}

static PyObject *snapshot_value(const th11_snapshot *s) {
    PyObject *enemies = NULL, *bullets = NULL, *items = NULL, *lasers = NULL, *result = NULL;
    enemies = PyList_New((Py_ssize_t)s->enemies.size);
    if (!enemies)
        goto done;
    for (size_t i = 0; i < s->enemies.size; i++) {
        const th11_enemy *e = &s->enemies.data[i];
        PyObject *row = Py_BuildValue("(ffffifIi)", e->x, e->y, e->width, e->height, (int)e->contact, e->contact_radius,
                                      e->flags, e->contact_timer);
        if (!row)
            goto done;
        PyList_SET_ITEM(enemies, i, row);
    }
    bullets = PyList_New((Py_ssize_t)s->bullets.size);
    if (!bullets)
        goto done;
    for (size_t i = 0; i < s->bullets.size; i++) {
        const th11_bullet *b = &s->bullets.data[i];
        PyObject *row = Py_BuildValue("(ffffffOi)", b->x, b->y, b->width, b->height, b->dx, b->dy,
                                      b->circular ? Py_True : Py_False, b->flags);
        if (!row)
            goto done;
        PyList_SET_ITEM(bullets, i, row);
    }
    items = PyList_New((Py_ssize_t)s->items.size);
    if (!items)
        goto done;
    for (size_t i = 0; i < s->items.size; i++) {
        const th11_item *item = &s->items.data[i];
        PyObject *row = Py_BuildValue("(ffi)", item->x, item->y, item->kind);
        if (!row)
            goto done;
        PyList_SET_ITEM(items, i, row);
    }
    lasers = PyList_New((Py_ssize_t)s->lasers.size);
    if (!lasers)
        goto done;
    for (size_t i = 0; i < s->lasers.size; i++) {
        const th11_laser *l = &s->lasers.data[i];
        PyObject *row =
            l->timed
                ? Py_BuildValue("(fffffIIiiiifff)", l->x, l->y, l->width, l->length, l->angle, l->phase, l->track,
                                l->timer, l->warning, l->widening, l->active, l->growth, l->max_length, l->target_width)
                : Py_BuildValue("(fffffOIiiiifffff)", l->x, l->y, l->width, l->length, l->angle, Py_None, l->track,
                                l->timer, 0, 0, 0, l->growth, l->max_length, 0.0, l->dx, l->dy);
        if (!row)
            goto done;
        PyList_SET_ITEM(lasers, i, row);
    }
    result = Py_BuildValue("(Iiiiffii(iiiii)OOOO)", s->score, s->power, s->max_power, s->power_unit, s->x, s->y,
                           s->speed, s->focus_speed, s->player_state, s->state_timer, s->invulnerability,
                           s->bomb_active, s->normal_block, enemies, bullets, items, lasers);
done:
    Py_XDECREF(lasers);
    Py_XDECREF(items);
    Py_XDECREF(bullets);
    Py_XDECREF(enemies);
    return result;
}

static PyObject *session_snapshot(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th11_read_snapshot(self->session, &self->snapshot)))
        return NULL;
    return snapshot_value(&self->snapshot);
}

static PyMethodDef session_methods[] = {
    {"close", (PyCFunction)session_close, METH_NOARGS, "Release held keys and close the process."},
    {"start", (PyCFunction)session_start, METH_NOARGS, "Attach the TH11 keyboard queue."},
    {"stop", (PyCFunction)session_stop, METH_NOARGS, "Detach the TH11 keyboard queue."},
    {"status", (PyCFunction)session_status, METH_NOARGS, "Read clock, pause state, cursor and lives."},
    {"set_input", (PyCFunction)session_set_input, METH_O, "Set the TH11 Action mask."},
    {"snapshot", (PyCFunction)session_snapshot, METH_NOARGS, "Read a game snapshot."},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot session_slots[] = {
    {Py_tp_new, session_new},
    {Py_tp_dealloc, session_dealloc},
    {Py_tp_methods, session_methods},
    {0, NULL},
};

static PyType_Spec session_spec = {
    .name = "auto_th11._native.Session",
    .basicsize = sizeof(py_th11_session),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = session_slots,
};

static PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    .m_name = "auto_th11._native",
    .m_size = 0,
};

PyMODINIT_FUNC PyInit__native(void) {
    PyObject *module = PyModule_Create(&module_definition);
    if (module == NULL) {
        return NULL;
    }
    if (PyModule_Add(module, "Session", PyType_FromModuleAndSpec(module, &session_spec, NULL)) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
