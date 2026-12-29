#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "auto_th15/auto_th15.h"

typedef struct {
    PyObject_HEAD th15_session *session;
    th15_snapshot snapshot;
} py_th15_session;

static bool success(th15_result result) {
    switch (result.tag) {
    case TH15_OK:
        return true;
    case TH15_INVALID_ARGUMENT:
        PyErr_SetString(PyExc_ValueError, "Unsupported Action mask");
        break;
    case TH15_INVALID_SESSION:
        PyErr_SetString(PyExc_RuntimeError, "Session is closed");
        break;
    case TH15_NO_MEMORY:
        PyErr_NoMemory();
        break;
    case TH15_NOT_FOUND:
        PyErr_SetString(PyExc_RuntimeError, "No accessible th15.exe window with supported SHA-256");
        break;
    case TH15_WIN32_ERROR:
        PyErr_SetFromWindowsErr((int)result.value.win32_error);
        break;
    case TH15_NOT_LOADED:
        PyErr_SetString(PyExc_ReferenceError, "TH15 is not in a loaded stage");
        break;
    case TH15_INVALID_DATA:
    case TH15_INPUT_UNAVAILABLE:
        PyErr_SetString(PyExc_RuntimeError, result.value.message);
        break;
    }
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_RuntimeError, "Unknown TH15 result");
    return false;
}

static PyObject *session_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    py_th15_session *self;
    if (PyTuple_GET_SIZE(args) || (kwargs && PyDict_Size(kwargs)))
        return PyErr_Format(PyExc_TypeError, "Session() takes no arguments");
    self = (py_th15_session *)type->tp_alloc(type, 0);
    if (!self)
        return NULL;
    th15_snapshot_init(&self->snapshot);
    if (!success(th15_open(&self->session))) {
        Py_DECREF(self);
        return NULL;
    }
    return (PyObject *)self;
}

static void dispose(py_th15_session *self) {
    th15_snapshot_destroy(&self->snapshot);
    th15_close(self->session);
    self->session = NULL;
}

static void session_dealloc(py_th15_session *self) {
    PyTypeObject *type = Py_TYPE(self);
    dispose(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
}

static PyObject *session_close(py_th15_session *self, PyObject *ignored) {
    (void)ignored;
    if (self->session && !success(th15_stop(self->session)))
        return NULL;
    dispose(self);
    Py_RETURN_NONE;
}

static PyObject *session_start(py_th15_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th15_start_background(self->session)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_stop(py_th15_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th15_stop(self->session)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_set_input(py_th15_session *self, PyObject *argument) {
    long mask;
    if (!self->session)
        return PyErr_Format(PyExc_RuntimeError, "Session is closed");
    mask = PyLong_AsLong(argument);
    if (mask == -1 && PyErr_Occurred())
        return NULL;
    if (mask < 0 || mask > 255)
        return PyErr_Format(PyExc_ValueError, "Unsupported Action mask");
    if (!success(th15_set_input(self->session, (unsigned)mask)))
        return NULL;
    Py_RETURN_NONE;
}

static PyObject *session_status(py_th15_session *self, PyObject *ignored) {
    th15_status state;
    (void)ignored;
    if (!success(th15_read_status(self->session, &state)))
        return NULL;
    return Py_BuildValue("(iiiiIOiii)", state.clock, state.stage, state.chapter, state.difficulty, state.mode,
                         state.loaded ? Py_True : Py_False, state.menu, state.page, state.cursor);
}

static PyObject *snapshot_value(const th15_snapshot *s) {
    PyObject *result = NULL;
    PyObject *enemies = NULL, *contacts = NULL, *bullets = NULL, *lasers = NULL, *items = NULL;
    enemies = PyTuple_New((Py_ssize_t)s->enemies.size);
    if (!enemies)
        goto done;
    for (size_t i = 0; i < s->enemies.size; ++i) {
        const th15_enemy *e = &s->enemies.data[i];
        PyObject *row = Py_BuildValue("(ffI)", e->x, e->y, e->flags);
        if (!row)
            goto done;
        PyTuple_SET_ITEM(enemies, i, row);
    }
    contacts = PyTuple_New((Py_ssize_t)s->contacts.size);
    if (!contacts)
        goto done;
    for (size_t i = 0; i < s->contacts.size; ++i) {
        const th15_contact *c = &s->contacts.data[i];
        PyObject *row = Py_BuildValue("(ffffi)", c->x, c->y, c->size_x, c->size_y, (int)c->shape);
        if (!row)
            goto done;
        PyTuple_SET_ITEM(contacts, i, row);
    }
    bullets = PyTuple_New((Py_ssize_t)s->bullets.size);
    if (!bullets)
        goto done;
    for (size_t i = 0; i < s->bullets.size; ++i) {
        const th15_bullet *b = &s->bullets.data[i];
        PyObject *row = Py_BuildValue("(ffffffIO)", b->x, b->y, b->size_x, b->size_y, b->dx, b->dy, b->flags,
                                      b->hit_test_enabled ? Py_True : Py_False);
        if (!row)
            goto done;
        PyTuple_SET_ITEM(bullets, i, row);
    }
    lasers = PyTuple_New((Py_ssize_t)s->lasers.size);
    if (!lasers)
        goto done;
    for (size_t i = 0; i < s->lasers.size; ++i) {
        const th15_laser *l = &s->lasers.data[i];
        PyObject *row = Py_BuildValue("(fffffIiIifffffiifiiiifff)", l->x, l->y, l->width, l->length, l->angle, l->id,
                                      (int)l->kind, l->track, l->age, l->growth, l->max_length, l->dx, l->dy,
                                      l->growth_inset, l->phase, l->timer, l->phase_time, l->warning, l->widening,
                                      l->active, l->fade, l->full_width, l->raw_width, l->clock_rate);
        if (!row)
            goto done;
        PyTuple_SET_ITEM(lasers, i, row);
    }
    items = PyTuple_New((Py_ssize_t)s->items.size);
    if (!items)
        goto done;
    for (size_t i = 0; i < s->items.size; ++i) {
        const th15_item *p = &s->items.data[i];
        PyObject *row = Py_BuildValue("(ffII)", p->x, p->y, p->kind, p->state);
        if (!row)
            goto done;
        PyTuple_SET_ITEM(items, i, row);
    }
    result = Py_BuildValue("(IiiiiffOOOOO(iiiO))", s->score, s->power, s->max_power, s->lives, s->bombs, s->x, s->y,
                           enemies, contacts, bullets, lasers, items, s->player_state, s->state_age, s->invulnerability,
                           s->bomb_gate ? Py_True : Py_False);
done:
    Py_XDECREF(items);
    Py_XDECREF(lasers);
    Py_XDECREF(bullets);
    Py_XDECREF(contacts);
    Py_XDECREF(enemies);
    return result;
}

static PyObject *session_snapshot(py_th15_session *self, PyObject *ignored) {
    (void)ignored;
    if (!success(th15_read_snapshot_with_items(self->session, &self->snapshot)))
        return NULL;
    return snapshot_value(&self->snapshot);
}

static PyMethodDef session_methods[] = {
    {"close", (PyCFunction)session_close, METH_NOARGS, "Release held keys and close the process."},
    {"start", (PyCFunction)session_start, METH_NOARGS, "Attach the TH15 keyboard queue."},
    {"stop", (PyCFunction)session_stop, METH_NOARGS, "Detach the TH15 keyboard queue."},
    {"status", (PyCFunction)session_status, METH_NOARGS, "Read stage clock and screen state."},
    {"set_input", (PyCFunction)session_set_input, METH_O, "Set the TH15 Action mask."},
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
    .name = "auto_th15._native.Session",
    .basicsize = sizeof(py_th15_session),
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = session_slots,
};

static PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    .m_name = "auto_th15._native",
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
