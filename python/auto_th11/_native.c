#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdbool.h>
#include <wchar.h>
#include <windows.h>
#include <wincrypt.h>

#include "keyboard.h"
#include "snapshot.h"

typedef struct {
    PyObject_HEAD HANDLE process;
    HWND window;
    DWORD owner;
    DWORD target;
    HANDLE lease;
} py_th11_session;

static const BYTE TH11_SHA256[] = {
    0x29, 0x78, 0xB1, 0x7F, 0x61, 0x84, 0xD1, 0x00, 0xD2, 0x49, 0xD4, 0x31, 0x13, 0x48, 0xDD, 0x30,
    0xC5, 0xC3, 0x2E, 0xC7, 0x5C, 0x01, 0x4B, 0x66, 0x7A, 0x52, 0x5B, 0x79, 0x7D, 0x3D, 0x88, 0x13,
};

static bool matches_image(const WCHAR *path) {
    HANDLE file =
        CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    HCRYPTPROV provider = 0;
    HCRYPTHASH hash = 0;
    BYTE buffer[16384];
    BYTE digest[sizeof(TH11_SHA256)];
    DWORD size = sizeof(digest);
    DWORD count;
    bool matches = false;

    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }
    if (!CryptAcquireContextW(&provider, NULL, NULL, PROV_RSA_AES, CRYPT_VERIFYCONTEXT) ||
        !CryptCreateHash(provider, CALG_SHA_256, 0, 0, &hash)) {
        goto done;
    }
    while (ReadFile(file, buffer, sizeof(buffer), &count, NULL)) {
        if (count == 0) {
            matches = CryptGetHashParam(hash, HP_HASHVAL, digest, &size, 0) && size == sizeof(digest) &&
                      memcmp(digest, TH11_SHA256, size) == 0;
            break;
        }
        if (!CryptHashData(hash, buffer, count, 0)) {
            break;
        }
    }
done:
    if (hash != 0) {
        CryptDestroyHash(hash);
    }
    if (provider != 0) {
        CryptReleaseContext(provider, 0);
    }
    CloseHandle(file);
    return matches;
}

static bool owns_window(HANDLE process, HWND window) {
    DWORD pid = 0;
    return GetWindowThreadProcessId(window, &pid) != 0 && pid == GetProcessId(process) &&
           WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
}

static BOOL CALLBACK find_window(HWND window, LPARAM data) {
    py_th11_session *self = (py_th11_session *)data;
    WCHAR path[32768];
    DWORD length = ARRAYSIZE(path);
    DWORD pid = 0;
    HANDLE process;

    if (!IsWindowVisible(window) || GetWindow(window, GW_OWNER) != NULL || !GetWindowThreadProcessId(window, &pid)) {
        return TRUE;
    }
    process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
    if (process == NULL) {
        return TRUE;
    }
    if (QueryFullProcessImageNameW(process, 0, path, &length)) {
        const WCHAR *name = wcsrchr(path, L'\\');
        if (name != NULL && _wcsicmp(name + 1, L"th11.exe") == 0 && matches_image(path) &&
            owns_window(process, window)) {
            /* Keep the verified process alive for the identity check when adding read access. */
            HANDLE reader = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, FALSE, pid);
            if (reader != NULL && owns_window(process, window)) {
                self->process = reader;
                reader = NULL;
                self->window = window;
            }
            if (reader != NULL) {
                CloseHandle(reader);
            }
        }
    }
    CloseHandle(process);
    return self->process == NULL;
}

static PyObject *session_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    py_th11_session *self;
    if (PyTuple_GET_SIZE(args) || (kwargs != NULL && PyDict_Size(kwargs))) {
        return PyErr_Format(PyExc_TypeError, "Session() takes no arguments");
    }
    self = (py_th11_session *)type->tp_alloc(type, 0);
    if (self == NULL) {
        return NULL;
    }
    if (!EnumWindows(find_window, (LPARAM)self) && self->process == NULL) {
        DWORD error = GetLastError();
        Py_DECREF(self);
        return PyErr_SetFromWindowsErr((int)error);
    }
    if (self->process == NULL) {
        Py_DECREF(self);
        return PyErr_Format(PyExc_RuntimeError, "No accessible th11.exe window with supported SHA-256");
    }
    return (PyObject *)self;
}

static bool ensure_open(py_th11_session *self) {
    if (self->process == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Session is closed");
        return false;
    }
    return true;
}

/* Only attach to the verified game thread. WM_ACTIVATEAPP controls TH11's
 * own polling flag; it does not move the foreground window. */
/* Do not leave a synthetic deactivation queued behind a real activation. */
static bool notify_polling(HWND window, bool enabled) {
    return SendMessageTimeoutW(window, WM_ACTIVATEAPP, enabled, 0, SMTO_ABORTIFHUNG | SMTO_BLOCK, 250, NULL) != 0;
}

static bool release_input(py_th11_session *self) {
    bool ok = true;
    if (self->owner != 0) {
        /* Detaching resets keyboard state. Never write to the shared queue
         * during cleanup: the user may already have switched to TH11. */
        if (!AttachThreadInput(self->owner, self->target, FALSE) &&
            WaitForSingleObject(self->process, 0) != WAIT_OBJECT_0) {
            return false; /* Keep the lease and thread IDs for a close retry. */
        }
        self->owner = 0;
        if (owns_window(self->process, self->window) && !game_is_foreground(self->target)) {
            ok = notify_polling(self->window, false);
            /* A real activation may have raced the bounded send. */
            if (GetForegroundWindow() == self->window && owns_window(self->process, self->window)) {
                ok = notify_polling(self->window, true);
            }
        }
    }
    if (self->lease != NULL) {
        CloseHandle(self->lease);
        self->lease = NULL;
    }
    return ok;
}

static bool update_keyboard(py_th11_session *self, unsigned mask) {
    HWND active = GetForegroundWindow();
    DWORD thread = active ? GetWindowThreadProcessId(active, NULL) : 0;
    BYTE keys[256];
    bool polling;
    if (!owns_window(self->process, self->window) || !IsWindowVisible(self->window) || IsIconic(self->window) ||
        GetWindowThreadProcessId(self->window, NULL) != self->target ||
        !queue_allowed(self->owner, self->target, thread, active == self->window)) {
        PyErr_SetString(PyExc_RuntimeError, "TH11 window or input queue unavailable");
        return false;
    }
    if (!th11_keyboard_state(self->process, &polling)) {
        return false;
    }
    /* Recover a focus loss or a stale deactivation in either focus state. */
    if (!polling && !notify_polling(self->window, true)) {
        PyErr_SetString(PyExc_RuntimeError, "TH11 keyboard activation failed");
        return false;
    }
    if (!GetKeyboardState(keys)) {
        PyErr_SetFromWindowsErr(0);
        return false;
    }
    apply_action(keys, mask);
    if (!SetKeyboardState(keys)) {
        PyErr_SetFromWindowsErr(0);
        return false;
    }
    return true;
}

static PyObject *session_start(py_th11_session *self, PyObject *ignored) {
    MSG msg;
    bool polling;
    HWND active = GetForegroundWindow();
    DWORD owner = GetCurrentThreadId();
    (void)ignored;
    if (!ensure_open(self))
        return NULL;
    if (self->owner != 0)
        return PyErr_Format(PyExc_RuntimeError, "Input already active");
    self->target = GetWindowThreadProcessId(self->window, NULL);
    if (!owns_window(self->process, self->window) || IsIconic(self->window) || !active ||
        !queue_allowed(owner, self->target, GetWindowThreadProcessId(active, NULL), active == self->window)) {
        return PyErr_Format(PyExc_RuntimeError, "TH11 requires an available, non-minimized window");
    }
    if (!th11_keyboard_state(self->process, &polling)) {
        return NULL;
    }
    self->lease = CreateMutexW(NULL, FALSE, L"Local\\auto_th11_keyboard");
    if (!self->lease || GetLastError() == ERROR_ALREADY_EXISTS) {
        release_input(self);
        return PyErr_Format(PyExc_RuntimeError, "Cannot acquire exclusive TH11 input");
    }
    /* Ensure the controller has a queue before attaching. */
    PeekMessageW(&msg, NULL, 0, 0, PM_NOREMOVE);
    if (!AttachThreadInput(owner, self->target, TRUE)) {
        DWORD error = GetLastError();
        release_input(self);
        return PyErr_SetFromWindowsErr((int)error);
    }
    self->owner = owner;
    if (!update_keyboard(self, 0)) {
        release_input(self);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *session_set_input(py_th11_session *self, PyObject *argument) {
    long mask;
    if (!ensure_open(self))
        return NULL;
    mask = PyLong_AsLong(argument);
    if (mask == -1 && PyErr_Occurred())
        return NULL;
    if (mask < 0 || mask >= (1L << ARRAYSIZE(KEY_CODES))) {
        return PyErr_Format(PyExc_ValueError, "Unsupported Action mask");
    }
    if (self->owner != GetCurrentThreadId()) {
        return PyErr_Format(PyExc_RuntimeError, "TH11 input is not active on this thread");
    }
    if (!update_keyboard(self, (unsigned)mask)) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *session_snapshot(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    return ensure_open(self) ? th11_snapshot(self->process) : NULL;
}

static PyObject *session_status(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    return ensure_open(self) ? th11_status(self->process) : NULL;
}

static PyObject *session_stop(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (!ensure_open(self))
        return NULL;
    if (!release_input(self))
        return PyErr_Format(PyExc_RuntimeError, "Failed to detach TH11 input");
    Py_RETURN_NONE;
}

static void close_handles(py_th11_session *self) {
    if (self->lease != NULL) {
        CloseHandle(self->lease);
        self->lease = NULL;
    }
    if (self->process != NULL) {
        CloseHandle(self->process);
        self->process = NULL;
    }
}

static PyObject *session_close(py_th11_session *self, PyObject *ignored) {
    (void)ignored;
    if (!release_input(self))
        return PyErr_Format(PyExc_RuntimeError, "Failed to detach TH11 input");
    close_handles(self);
    Py_RETURN_NONE;
}

/* At most one session can own the named lease. If the last detach attempt
 * fails, block new controllers until interpreter teardown rather than share
 * a potentially attached queue. The module owns the quarantined handle. */
typedef struct {
    HANDLE failed_lease;
} module_state;

static void module_free(void *module) {
    module_state *state = PyModule_GetState((PyObject *)module);
    if (state && state->failed_lease) {
        CloseHandle(state->failed_lease);
    }
}

static void session_dealloc(py_th11_session *self) {
    PyTypeObject *type = Py_TYPE(self);
    if (!release_input(self) && self->owner != 0) {
        module_state *state = PyType_GetModuleState(type);
        state->failed_lease = self->lease;
        self->lease = NULL;
    }
    close_handles(self);
    type->tp_free((PyObject *)self);
    Py_DECREF(type);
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
    .m_size = sizeof(module_state),
    .m_free = module_free,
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
