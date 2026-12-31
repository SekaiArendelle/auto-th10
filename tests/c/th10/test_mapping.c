/* Locks down the translation from C result tags to Python exceptions in
 * python/auto_th10/_native.c.
 *
 * That translation is the one part of the binding the Python suites cannot
 * reach: they drive a real Session, so they only ever produce the failures a
 * running game and a real file system produce, and every other tag in the public
 * header goes untested. Here the C results are built by hand and handed to the
 * mapping functions, so both the exception a caller catches and the attributes
 * it reads are pinned down tag by tag.
 *
 * The binding is included rather than linked because the mapping functions are
 * static, which is what keeps them out of the module's namespace. An interpreter
 * is started to give them somewhere to report into, and PyInit__native() is
 * called so the module - and the exception objects the mapping uses - exist the
 * way CPython creates them.
 *
 * Only two checks are left out, and both need a live Session rather than a
 * hand-built result: session_scene()'s unknown-scene error and session_screen()'s
 * unknown-screen one. */
#include "../../../python/auto_th10/_native.c"

#include "test.h"

/* Domain checks consume the pending Python exception and retain it only for
 * the current case, so type, attributes and message can be checked together. */
static PyObject *take_exception(void) {
    PyObject *type = NULL, *value = NULL, *traceback = NULL;
    PyErr_Fetch(&type, &value, &traceback);
    PyErr_NormalizeException(&type, &value, &traceback);
    Py_XDECREF(traceback);
    Py_XDECREF(type);
    return value;
}

static void mapping_check(test_context *test, bool passed, const char *description, const char *detail) {
    if (!test_check(test, passed, description, __FILE__, __LINE__))
        fprintf(stderr, "  %s\n", detail);
}

static PyObject *expected_exception(test_context *test, PyObject **last, PyObject *expected, const char *description) {
    int matches;
    if (*last != NULL)
        return *last;
    *last = take_exception();
    matches = *last ? PyObject_IsInstance(*last, expected) : 0;
    if (matches < 0)
        PyErr_Clear();
    mapping_check(test, matches == 1, description, "expected exception type was not raised");
    return *last;
}

static void check_exception(test_context *test, PyObject **last, PyObject *expected, const char *description) {
    (void)expected_exception(test, last, expected, description);
}

static void check_attribute(test_context *test, PyObject **last, PyObject *expected, const char *attribute,
                            const char *wanted, const char *description) {
    PyObject *value = expected_exception(test, last, expected, description);
    PyObject *item = value ? PyObject_GetAttrString(value, attribute) : NULL;
    PyObject *text = item ? PyObject_Str(item) : NULL;
    const char *shown = text ? PyUnicode_AsUTF8(text) : NULL;
    char detail[256];
    snprintf(detail, sizeof(detail), "%s reads as %s, expected %s", attribute, shown ? shown : "<missing>", wanted);
    mapping_check(test, shown && strcmp(shown, wanted) == 0, description, detail);
    PyErr_Clear();
    Py_XDECREF(text);
    Py_XDECREF(item);
}

static void check_message(test_context *test, PyObject **last, PyObject *expected, const char *needle,
                          const char *description) {
    PyObject *value = expected_exception(test, last, expected, description);
    PyObject *text = value ? PyObject_Str(value) : NULL;
    PyObject *wanted = PyUnicode_FromString(needle);
    int found = text && wanted ? PyUnicode_Contains(text, wanted) : 0;
    mapping_check(test, found == 1, description, needle);
    PyErr_Clear();
    Py_XDECREF(wanted);
    Py_XDECREF(text);
}

static void check_subclass(test_context *test, PyObject *derived, PyObject *base, const char *description) {
    mapping_check(test, PyObject_IsSubclass(derived, base) == 1, description,
                  "exception does not derive from the expected base");
    PyErr_Clear();
}

static void test_resources(test_context *test) {
    const th10_resource items[] = {{1.0f, 2.0f, TH10_RESOURCE_LARGE_POWER}, {3.0f, 4.0f, UINT32_MAX}};
    PyObject *actual = build_resources(items, 2);
    PyObject *expected = Py_BuildValue("[(ddi)(ddI)]", 1.0, 2.0, 4, 3.0, 4.0, (unsigned int)UINT32_MAX);
    CHECK(actual && expected && PyObject_RichCompareBool(actual, expected, Py_EQ) == 1);
    PyErr_Clear();
    Py_XDECREF(expected);
    Py_XDECREF(actual);
}

#define RAISE(expression) \
    do { \
        Py_CLEAR(last_exception); \
        (void)(expression); \
    } while (0)

static void test_exception_hierarchy(test_context *test) {
    /* The named exceptions are what the Python layer re-exports and what the
     * episode lifecycle catches by name, so they have to be RuntimeErrors: that
     * is what they were before they had names, and a caller that knows only the
     * old behaviour must keep working. */
    check_subclass(test, gameplay_not_active_error, PyExc_RuntimeError, "GameplayNotActive");
    check_subclass(test, session_closed_error, PyExc_RuntimeError, "SessionClosedError");
    check_subclass(test, game_not_found_error, PyExc_RuntimeError, "GameNotFound");
}

static void test_open(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_open() */
    RAISE(raise_open_result((th10_open_result){.tag = TH10_OPEN_WINDOW_NOT_FOUND}));
    check_exception(test, &last_exception, game_not_found_error, "open: the window was not found");
    RAISE(raise_open_result((th10_open_result){
        .tag = TH10_OPEN_ENUM_WINDOWS_FAILED,
        .value.win32_error = {.code = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "open: EnumWindows failed");
    RAISE(raise_open_result((th10_open_result){
        .tag = TH10_OPEN_GET_PROCESS_ID_FAILED,
        .value.win32_error = {.code = 6},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "6", "open: the window has no process");
    RAISE(raise_open_result((th10_open_result){
        .tag = TH10_OPEN_PROCESS_FAILED,
        .value.win32_error = {.code = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "open: the process could not be opened");
    RAISE(raise_open_result((th10_open_result){.tag = TH10_OPEN_OUT_OF_MEMORY}));
    check_exception(test, &last_exception, PyExc_MemoryError, "open: out of memory");
    RAISE(raise_open_result((th10_open_result){.tag = TH10_OPEN_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "open: a success in an error mapper is a binding bug");
    RAISE(raise_open_result((th10_open_result){.tag = (th10_open_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "open: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_set_input(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_set_input() */
    RAISE(raise_input_result((th10_input_result){.tag = TH10_INPUT_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "input: the session is closed");
    RAISE(raise_input_result((th10_input_result){
        .tag = TH10_INPUT_UNSUPPORTED_ACTION,
        .value.unsupported_action = {.unsupported_bits = 0x100},
    }));
    check_exception(test, &last_exception, PyExc_ValueError, "input: an unsupported mask is a ValueError");
    check_message(test, &last_exception, PyExc_ValueError, "unsupported action bits: 0x100",
                  "input: the offending bits are named");
    RAISE(raise_input_result((th10_input_result){
        .tag = TH10_INPUT_SEND_FAILED,
        .value.send_failed = {.requested_count = 4, .inserted_count = 3, .win32_error = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "input: SendInput failed");
    check_message(test, &last_exception, PyExc_OSError, "3 of 4 events", "input: the counts are in the message");
    RAISE(raise_input_result((th10_input_result){
        .tag = TH10_INPUT_SEND_FAILED,
        .value.send_failed = {.requested_count = 3, .inserted_count = 2, .win32_error = 0},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "None",
                    "input: UIPI reports no Win32 error, and winerror says so");
    RAISE(raise_input_result((th10_input_result){.tag = TH10_INPUT_BRIDGE_INCOMPATIBLE}));
    check_exception(test, &last_exception, PyExc_RuntimeError, "input: an incompatible game is rejected");
    check_message(test, &last_exception, PyExc_RuntimeError, "original, th10chs, or th10cht",
                  "input: the verified executable set is named");
    RAISE(raise_input_result((th10_input_result){
        .tag = TH10_INPUT_BRIDGE_FAILED,
        .value.bridge_failed =
            {
                .operation = TH10_INPUT_BRIDGE_WRITE_PATCH,
                .win32_error = 5,
            },
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "input: a bridge Win32 failure");
    check_message(test, &last_exception, PyExc_OSError, "operation 10", "input: the failed bridge step is named");
    RAISE(raise_input_result((th10_input_result){.tag = TH10_INPUT_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "input: a success in an error mapper is a binding bug");
    RAISE(raise_input_result((th10_input_result){.tag = (th10_input_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "input: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_close(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_close() */
    RAISE(raise_close_result((th10_close_result){.tag = TH10_CLOSE_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "close: the session is already closed");
    RAISE(raise_close_result((th10_close_result){
        .tag = TH10_CLOSE_INPUT_RELEASE_FAILED,
        .value.input_release_failed =
            {.tag = TH10_INPUT_SEND_FAILED,
             .value.send_failed = {.requested_count = 2, .inserted_count = 0, .win32_error = 5}},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "close: a release failure keeps the detail");
    RAISE(raise_close_result((th10_close_result){
        .tag = TH10_CLOSE_HANDLE_FAILED,
        .value.handle_failed = {.win32_error = 6},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "6", "close: CloseHandle failed");
    RAISE(raise_close_result((th10_close_result){
        .tag = TH10_CLOSE_INPUT_AND_HANDLE_FAILED,
        .value.input_and_handle_failed = {.input = {.tag = TH10_INPUT_SEND_FAILED}, .win32_error = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "close: both failures at once");
    check_message(test, &last_exception, PyExc_OSError, "releasing the input failed", "close: both failures are named");
    RAISE(raise_close_result((th10_close_result){.tag = TH10_CLOSE_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "close: a success in an error mapper is a binding bug");
    RAISE(raise_close_result((th10_close_result){.tag = (th10_close_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "close: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_read_snapshot(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_read_snapshot() */
    RAISE(raise_snapshot_result((th10_snapshot_result){.tag = TH10_SNAPSHOT_INVALID_ARGUMENT}));
    check_exception(test, &last_exception, PyExc_SystemError,
                    "snapshot: a rejected internal argument is a binding bug");
    RAISE(raise_snapshot_result((th10_snapshot_result){.tag = TH10_SNAPSHOT_NOT_IN_GAME}));
    check_exception(test, &last_exception, gameplay_not_active_error, "snapshot: no stage is loaded");
    RAISE(raise_snapshot_result((th10_snapshot_result){
        .tag = TH10_SNAPSHOT_READ_FAILED,
        .value.read_failed = {.address = 0x474C88u, .requested_size = 4, .bytes_read = 0, .win32_error = 299},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "299",
                    "snapshot: a failed read carries the code");
    check_message(test, &last_exception, PyExc_OSError, "requested 4 bytes, read 0",
                  "snapshot: a failed read carries the byte counts");
    RAISE(raise_snapshot_result((th10_snapshot_result){
        .tag = TH10_SNAPSHOT_ALLOCATION_FAILED,
        .value.allocation_failed = {.array = TH10_SNAPSHOT_ENEMIES, .requested_capacity = 8, .element_size = 16},
    }));
    check_message(test, &last_exception, PyExc_MemoryError, "enemies", "snapshot: the failed array is named");
    RAISE(raise_snapshot_result((th10_snapshot_result){
        .tag = TH10_SNAPSHOT_ALLOCATION_FAILED,
        .value.allocation_failed = {.array = (th10_snapshot_array)999},
    }));
    check_message(test, &last_exception, PyExc_MemoryError, "unknown array",
                  "snapshot: an invalid array has a fallback");
    for (size_t i = 0; i < 2; ++i) {
        th10_snapshot_array array = i == 0 ? TH10_SNAPSHOT_ENEMIES : TH10_SNAPSHOT_ENEMY_LASERS;
        RAISE(raise_snapshot_result((th10_snapshot_result){
            .tag = TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED,
            .value.list_limit_exceeded = {.array = array, .limit = 4096, .unread_node = 0x1234ABCD},
        }));
        check_message(test, &last_exception, PyExc_RuntimeError, i == 0 ? "enemies" : "enemy lasers",
                      "snapshot: unterminated list names the array");
        check_message(test, &last_exception, PyExc_RuntimeError, "4096 nodes", "snapshot: list limit is preserved");
        check_message(test, &last_exception, PyExc_RuntimeError, "unread node 0x1234abcd",
                      "snapshot: unread node is preserved without a Win32 read failure");
    }
    RAISE(raise_snapshot_result((th10_snapshot_result){.tag = TH10_SNAPSHOT_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError,
                    "snapshot: a success in an error mapper is a binding bug");
    RAISE(raise_snapshot_result((th10_snapshot_result){.tag = (th10_snapshot_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "snapshot: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_write_screen_cursor(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_write_screen_cursor() */
    RAISE(raise_write_result((th10_write_result){.tag = TH10_WRITE_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "write: the session is closed");
    RAISE(raise_write_result((th10_write_result){.tag = TH10_WRITE_UNSUPPORTED_SCREEN}));
    check_exception(test, &last_exception, PyExc_RuntimeError,
                    "write: a screen with no cursor is not an argument error");
    RAISE(raise_write_result((th10_write_result){
        .tag = TH10_WRITE_INVALID_ARGUMENT,
        .value.invalid_argument = {.entry = 91, .count = 91},
    }));
    check_exception(test, &last_exception, PyExc_ValueError, "write: an entry outside the list is a ValueError");
    check_message(test, &last_exception, PyExc_ValueError, "0..90", "write: the range it has is named");
    RAISE(raise_write_result((th10_write_result){
        .tag = TH10_WRITE_READ_FAILED,
        .value.read_failed = {.address = 0x477830u, .requested_size = 4, .bytes_read = 0, .win32_error = 299},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "299", "write: a failed read carries the code");
    RAISE(raise_write_result((th10_write_result){
        .tag = TH10_WRITE_FAILED,
        .value.write_failed = {.address = 0xA8334ECu, .requested_size = 4, .bytes_written = 0, .win32_error = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "write: a failed write carries the code");
    check_message(test, &last_exception, PyExc_OSError, "WriteProcessMemory", "write: the failed call is named");
    RAISE(raise_write_result((th10_write_result){.tag = TH10_WRITE_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "write: a success in an error mapper is a binding bug");
    RAISE(raise_write_result((th10_write_result){.tag = (th10_write_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "write: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_read_screen(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_read_screen() */
    CHECK(screen_kind_name((th10_screen_kind)999) == NULL);
    RAISE(raise_screen_result((th10_screen_result){.tag = TH10_SCREEN_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "screen: the session is closed");
    RAISE(raise_screen_result((th10_screen_result){
        .tag = TH10_SCREEN_READ_FAILED,
        .value.read_failed = {.address = 0x477830u, .requested_size = 4, .bytes_read = 0, .win32_error = 299},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "299", "screen: a failed read carries the code");
    RAISE(raise_screen_result((th10_screen_result){.tag = TH10_SCREEN_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "screen: a success in an error mapper is a binding bug");
    RAISE(raise_screen_result((th10_screen_result){.tag = (th10_screen_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "screen: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_read_stage_frames(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_read_stage_frames() */
    RAISE(raise_frames_result((th10_frames_result){
        .tag = TH10_FRAMES_READ_FAILED,
        .value.read_failed = {.address = 0x474C88u, .requested_size = 4, .bytes_read = 0, .win32_error = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "frames: a failed read carries the code");
    RAISE(raise_frames_result((th10_frames_result){.tag = TH10_FRAMES_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "frames: the session is closed");
    RAISE(raise_frames_result((th10_frames_result){.tag = TH10_FRAMES_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "frames: a success in an error mapper is a binding bug");
    RAISE(raise_frames_result((th10_frames_result){.tag = (th10_frames_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "frames: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_focus(test_context *test) {
    PyObject *last_exception = NULL;
    /* th10_focus() */
    RAISE(raise_focus_result((th10_focus_result){.tag = TH10_FOCUS_INVALID_SESSION}));
    check_exception(test, &last_exception, session_closed_error, "focus: the session is closed");
    RAISE(raise_focus_result((th10_focus_result){
        .tag = TH10_FOCUS_PERMISSION_AND_SET_REJECTED,
        .value.permission_and_set_rejected = {.win32_error = 5},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "focus: both refusals carry the code");
    check_message(test, &last_exception, PyExc_OSError, "AllowSetForegroundWindow", "focus: the failed call is named");
    RAISE(raise_focus_result((th10_focus_result){
        .tag = TH10_FOCUS_PERMISSION_AND_SET_REJECTED,
        .value.permission_and_set_rejected = {.win32_error = 0},
    }));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "None",
                    "focus: a refusal with no Win32 error says so instead of decoding 0");
    RAISE(raise_focus_result((th10_focus_result){.tag = TH10_FOCUS_REJECTED}));
    check_exception(test, &last_exception, PyExc_RuntimeError, "focus: a refused request is not an OSError");
    RAISE(raise_focus_result((th10_focus_result){.tag = TH10_FOCUS_SUCCESS}));
    check_exception(test, &last_exception, PyExc_SystemError, "focus: a success in an error mapper is a binding bug");
    RAISE(raise_focus_result((th10_focus_result){.tag = (th10_focus_result_tag)999}));
    check_exception(test, &last_exception, PyExc_SystemError, "focus: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
}

static void test_capture(test_context *test) {
    PyObject *last_exception = NULL;
    PyObject *path = PyUnicode_FromString("shot.bmp");
    REQUIRE(path);
    /* th10_capture() */
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_INVALID_ARGUMENT}, path));
    check_exception(test, &last_exception, PyExc_ValueError, "capture: a missing path is a ValueError");
    /* A window that draws nothing reports no Win32 error at all, so there is no
     * code to carry and this stays the plain RuntimeError it always was. */
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_PRINT_WINDOW_FAILED, .win32_error = 0}, path));
    check_exception(test, &last_exception, PyExc_RuntimeError,
                    "capture: a window that draws nothing is not an OSError");
    check_message(test, &last_exception, PyExc_RuntimeError, "PrintWindow", "capture: the failed call is named");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_PRINT_WINDOW_FAILED, .win32_error = 5}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "capture: PrintWindow failed");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_CLIENT_RECT_FAILED, .win32_error = 0}, path));
    check_exception(test, &last_exception, PyExc_RuntimeError, "capture: an empty client area is not a Win32 error");
    check_message(test, &last_exception, PyExc_RuntimeError, "client area", "capture: an empty client area is named");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_CLIENT_RECT_FAILED, .win32_error = 5}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5",
                    "capture: a failed measurement carries the code");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_CREATE_DC_FAILED, .win32_error = 5}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "capture: the device context failed");
    RAISE(
        raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_CREATE_BITMAP_FAILED, .win32_error = 5}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "winerror", "5", "capture: the bitmap failed");
    /* The two file tags carry errno, not a Win32 error, and the Python side has
     * to decode them that way: EACCES is errno 13, which as a Win32 code would
     * read as "the data is invalid". */
    RAISE(raise_capture_result(
        (th10_capture_result){.tag = TH10_CAPTURE_FILE_OPEN_FAILED, .win32_error = (uint32_t)EACCES}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "errno", "13", "capture: a file error keeps its errno");
    check_attribute(test, &last_exception, PyExc_OSError, "filename", "shot.bmp",
                    "capture: the file error names the file");
    RAISE(raise_capture_result(
        (th10_capture_result){.tag = TH10_CAPTURE_FILE_WRITE_FAILED, .win32_error = (uint32_t)EACCES}, path));
    check_attribute(test, &last_exception, PyExc_OSError, "errno", "13", "capture: a write error keeps its errno too");
    /* A short write is the failure that has no errno to report; the path still
     * belongs on the exception, and the message says what failed instead of
     * decoding a zero. */
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_FILE_OPEN_FAILED, .win32_error = 0}, path));
    check_message(test, &last_exception, PyExc_OSError, "could not be opened",
                  "capture: a file error with no errno says so");
    check_attribute(test, &last_exception, PyExc_OSError, "filename", "shot.bmp",
                    "capture: a file error names the file with or without an errno");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_FILE_WRITE_FAILED, .win32_error = 0}, path));
    check_message(test, &last_exception, PyExc_OSError, "could not be written",
                  "capture: a short write has no errno to report");
    check_attribute(test, &last_exception, PyExc_OSError, "filename", "shot.bmp",
                    "capture: a short write still names the file");
    RAISE(raise_capture_result((th10_capture_result){.tag = TH10_CAPTURE_SUCCESS}, path));
    check_exception(test, &last_exception, PyExc_SystemError, "capture: a success in an error mapper is a binding bug");
    RAISE(raise_capture_result((th10_capture_result){.tag = (th10_capture_result_tag)999}, path));
    check_exception(test, &last_exception, PyExc_SystemError, "capture: an unknown tag is a binding bug");

    Py_CLEAR(last_exception);
    Py_DECREF(path);
}

int main(void) {
    test_context context = {0};
    PyObject *module;
    int status;
    Py_Initialize();
    if (!test_check(&context, Py_IsInitialized(), "interpreter initialized", __FILE__, __LINE__))
        return test_result(&context);
    module = PyInit__native();
    if (!test_check(&context, module != NULL, "binding initialized", __FILE__, __LINE__)) {
        PyErr_Print();
        (void)Py_FinalizeEx();
        return test_result(&context);
    }
    RUN_TEST(&context, test_resources);
    RUN_TEST(&context, test_exception_hierarchy);
    RUN_TEST(&context, test_open);
    RUN_TEST(&context, test_set_input);
    RUN_TEST(&context, test_close);
    RUN_TEST(&context, test_read_snapshot);
    RUN_TEST(&context, test_write_screen_cursor);
    RUN_TEST(&context, test_read_screen);
    RUN_TEST(&context, test_read_stage_frames);
    RUN_TEST(&context, test_focus);
    RUN_TEST(&context, test_capture);
    Py_DECREF(module);
    status = Py_FinalizeEx();
    (void)test_check(&context, status == 0, "interpreter finalized", __FILE__, __LINE__);
    return test_result(&context);
}
