/*
 * th10ctl - command line driver for the auto-th10 C API.
 *
 * Attaches to a running Touhou 10 (Mountain of Faith) process through the
 * public C binding so that it can be exercised by hand, without going through
 * the Python extension. Every command attaches, acts, and detaches, the way a
 * one-shot command line tool does; no session needs to be kept alive, because a
 * single command can still hold an action down for a fixed time.
 *
 * Results go to stdout, failures to stderr, so `th10ctl -j snapshot` can be
 * piped straight into other tools, and no command ever waits for input, so the
 * tool is safe to run from a script.
 */

#include "auto_th10/auto_th10.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#pragma push_macro("TH10_UNREACHABLE")
#undef TH10_UNREACHABLE
#include "macros.h"

typedef struct action_entry {
    uint32_t value;
    const char *name;
} action_entry;

typedef enum input_backend {
    INPUT_BACKEND_BACKGROUND,
    INPUT_BACKEND_FOREGROUND,
} input_backend;

static const action_entry ACTIONS[] = {
    {TH10_ACTION_LEFT, "left"},
    {TH10_ACTION_RIGHT, "right"},
    {TH10_ACTION_UP, "up"},
    {TH10_ACTION_DOWN, "down"},
    {TH10_ACTION_SHOOT, "shoot"},
    {TH10_ACTION_FOCUS, "focus"},
    {TH10_ACTION_BOMB, "bomb"},
    {TH10_ACTION_ESCAPE, "escape"},
};

#define ACTION_COUNT (sizeof(ACTIONS) / sizeof(ACTIONS[0]))

/* SetConsoleCtrlHandler has no user-data parameter and invokes the handler
 * on another thread. Share only this flag, accessed through InterlockedExchange. */
static volatile LONG interrupted = 0;

static const char *input_backend_name(input_backend backend) {
    switch (backend) {
    case INPUT_BACKEND_BACKGROUND:
        return "background";
    case INPUT_BACKEND_FOREGROUND:
        return "foreground";
    }
    /* Only main selects a backend, and it rejects unrecognized names. */
    TH10_UNREACHABLE();
}

#pragma pop_macro("TH10_UNREACHABLE")

static void print_usage(input_backend backend) {
    printf("Usage: th10ctl [options] [command [arguments...]]\n"
           "\n"
           "Drives a running Touhou 10 (Mountain of Faith) process through the\n"
           "auto-th10 C binding. Every command attaches, acts, and detaches.\n"
           "\n"
           "Options:\n"
           "  -j, --json      print results as JSON\n"
           "  -v, --verbose   list every element of a snapshot\n"
           "      --input-backend <background|foreground>\n"
           "                   select hold's input path; background is the default\n"
           "  -h, --help      show this help\n"
           "\n"
           "Commands:\n"
           "  info                      attach to the game and report the session\n"
           "  focus                     hand the game the keyboard focus for manual\n"
           "                            keyboard input\n"
           "  scene                     report the screen family: menu or stage (one\n"
           "                            read, no waiting)\n"
           "  state                     report the screen: menu / playing / paused /\n"
           "                            game over\n"
           "  screen [cursor]           report the screen the game is driving and its\n"
           "                            cursor (ending menu vs. the name entry behind\n"
           "                            it); with a cursor, move that cursor instead\n"
           "  frames                    report the stage frame counter: it advances while\n"
           "                            playing and freezes while paused\n"
           "  snapshot                  read and print one snapshot\n"
           "  shot [file.bmp]           capture the game window (works in the background)\n"
           "  hold <spec> <ms>          press actions for <ms>, then release them again\n"
           "  watch [interval_ms] [n]   read snapshots repeatedly; n defaults to 10 and\n"
           "                            0 means until interrupted\n"
           "  windows                   list visible top level windows\n"
           "  launch <th10.exe> [ms]    start the game and wait for its window\n"
           "  help                      show this help\n"
           "\n"
           "Actions: left right up down shoot focus bomb escape\n"
           "\n"
           "Each hold starts with no actions. Separate names with spaces or commas;\n"
           "use '+' and '-' to adjust actions within the same command:\n"
           "  th10ctl hold \"shoot focus\" 500     hold both for 500 ms\n"
           "  th10ctl hold \"shoot +left\" 300     add left to shoot\n"
           "  th10ctl hold none 100              hold no actions for 100 ms\n"
           "  th10ctl --input-backend foreground hold left 300\n"
           "                                           use focus plus desktop input\n");
    printf("\nSelected input backend: %s\n", input_backend_name(backend));
}

#pragma push_macro("RETURN_TAG_NAME")
#undef RETURN_TAG_NAME
#define RETURN_TAG_NAME(tag_value)                                                                 \
    case tag_value:                                                                                \
        return #tag_value;

static const char *open_tag_name(th10_open_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_OPEN_SUCCESS)
        RETURN_TAG_NAME(TH10_OPEN_WINDOW_NOT_FOUND)
        RETURN_TAG_NAME(TH10_OPEN_ENUM_WINDOWS_FAILED)
        RETURN_TAG_NAME(TH10_OPEN_GET_PROCESS_ID_FAILED)
        RETURN_TAG_NAME(TH10_OPEN_PROCESS_FAILED)
        RETURN_TAG_NAME(TH10_OPEN_OUT_OF_MEMORY)
    }
    return "TH10_OPEN_UNKNOWN";
}

static const char *focus_tag_name(th10_focus_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_FOCUS_SUCCESS)
        RETURN_TAG_NAME(TH10_FOCUS_INVALID_SESSION)
        RETURN_TAG_NAME(TH10_FOCUS_PERMISSION_AND_SET_REJECTED)
        RETURN_TAG_NAME(TH10_FOCUS_REJECTED)
    }
    return "TH10_FOCUS_UNKNOWN";
}

static const char *input_tag_name(th10_input_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_INPUT_SUCCESS)
        RETURN_TAG_NAME(TH10_INPUT_INVALID_SESSION)
        RETURN_TAG_NAME(TH10_INPUT_UNSUPPORTED_ACTION)
        RETURN_TAG_NAME(TH10_INPUT_SEND_FAILED)
        RETURN_TAG_NAME(TH10_INPUT_BRIDGE_INCOMPATIBLE)
        RETURN_TAG_NAME(TH10_INPUT_BRIDGE_FAILED)
    }
    return "TH10_INPUT_UNKNOWN";
}

static const char *close_tag_name(th10_close_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_CLOSE_SUCCESS)
        RETURN_TAG_NAME(TH10_CLOSE_INVALID_SESSION)
        RETURN_TAG_NAME(TH10_CLOSE_INPUT_RELEASE_FAILED)
        RETURN_TAG_NAME(TH10_CLOSE_HANDLE_FAILED)
        RETURN_TAG_NAME(TH10_CLOSE_INPUT_AND_HANDLE_FAILED)
    }
    return "TH10_CLOSE_UNKNOWN";
}

static const char *snapshot_tag_name(th10_snapshot_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_SNAPSHOT_SUCCESS)
        RETURN_TAG_NAME(TH10_SNAPSHOT_INVALID_ARGUMENT)
        RETURN_TAG_NAME(TH10_SNAPSHOT_NOT_IN_GAME)
        RETURN_TAG_NAME(TH10_SNAPSHOT_READ_FAILED)
        RETURN_TAG_NAME(TH10_SNAPSHOT_ALLOCATION_FAILED)
        RETURN_TAG_NAME(TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED)
    }
    return "TH10_SNAPSHOT_UNKNOWN";
}

static const char *capture_tag_name(th10_capture_result_tag tag) {
    switch (tag) {
        RETURN_TAG_NAME(TH10_CAPTURE_SUCCESS)
        RETURN_TAG_NAME(TH10_CAPTURE_INVALID_ARGUMENT)
        RETURN_TAG_NAME(TH10_CAPTURE_CLIENT_RECT_FAILED)
        RETURN_TAG_NAME(TH10_CAPTURE_CREATE_DC_FAILED)
        RETURN_TAG_NAME(TH10_CAPTURE_CREATE_BITMAP_FAILED)
        RETURN_TAG_NAME(TH10_CAPTURE_PRINT_WINDOW_FAILED)
        RETURN_TAG_NAME(TH10_CAPTURE_FILE_OPEN_FAILED)
        RETURN_TAG_NAME(TH10_CAPTURE_FILE_WRITE_FAILED)
    }
    return "TH10_CAPTURE_UNKNOWN";
}

static const char *state_name(th10_state state) {
    switch (state) {
        RETURN_TAG_NAME(TH10_STATE_UNKNOWN)
        RETURN_TAG_NAME(TH10_STATE_MENU)
        RETURN_TAG_NAME(TH10_STATE_PLAYING)
        RETURN_TAG_NAME(TH10_STATE_PAUSED)
        RETURN_TAG_NAME(TH10_STATE_GAME_OVER)
    }
    return "TH10_STATE_UNKNOWN";
}

static const char *scene_name(th10_scene scene) {
    switch (scene) {
        RETURN_TAG_NAME(TH10_SCENE_UNKNOWN)
        RETURN_TAG_NAME(TH10_SCENE_MENU)
        RETURN_TAG_NAME(TH10_SCENE_STAGE)
    }
    return "TH10_SCENE_UNKNOWN";
}

static const char *screen_kind_name(th10_screen_kind kind) {
    switch (kind) {
        RETURN_TAG_NAME(TH10_SCREEN_KIND_UNKNOWN)
        RETURN_TAG_NAME(TH10_SCREEN_KIND_STAGE)
        RETURN_TAG_NAME(TH10_SCREEN_KIND_MENU)
        RETURN_TAG_NAME(TH10_SCREEN_KIND_PAUSE_MENU)
        RETURN_TAG_NAME(TH10_SCREEN_KIND_PAUSE_CONFIRM)
        RETURN_TAG_NAME(TH10_SCREEN_KIND_NAME_ENTRY)
    }
    return "TH10_SCREEN_KIND_UNKNOWN";
}

#pragma pop_macro("RETURN_TAG_NAME")

static void print_json_string(const char *text) {
    putchar('"');
    for (; *text != '\0'; ++text) {
        const unsigned char character = (unsigned char)*text;
        switch (character) {
        case '"':
            fputs("\\\"", stdout);
            break;
        case '\\':
            fputs("\\\\", stdout);
            break;
        case '\n':
            fputs("\\n", stdout);
            break;
        case '\r':
            fputs("\\r", stdout);
            break;
        case '\t':
            fputs("\\t", stdout);
            break;
        default:
            if (character < 0x20) {
                printf("\\u%04x", (unsigned)character);
            } else {
                putchar((int)character);
            }
            break;
        }
    }
    putchar('"');
}

static void format_actions(uint32_t mask, char *buffer, size_t size) {
    size_t used = 0;
    size_t index;

    if (size == 0) {
        return;
    }
    buffer[0] = '\0';
    for (index = 0; index < ACTION_COUNT; ++index) {
        const char *name;
        size_t length;

        if ((mask & ACTIONS[index].value) == 0) {
            continue;
        }
        name = ACTIONS[index].name;
        length = strlen(name);
        if (used + length + 2 > size) {
            break;
        }
        if (used != 0) {
            buffer[used++] = '|';
        }
        memcpy(buffer + used, name, length);
        used += length;
        buffer[used] = '\0';
    }
    if (used == 0) {
        (void)snprintf(buffer, size, "none");
    }
}

static void print_open_failure(const th10_open_result *result, bool json) {
    uint32_t win32_error = 0;
    bool has_win32_error = false;

    switch (result->tag) {
    case TH10_OPEN_ENUM_WINDOWS_FAILED:
    case TH10_OPEN_GET_PROCESS_ID_FAILED:
    case TH10_OPEN_PROCESS_FAILED:
        win32_error = result->value.win32_error.code;
        has_win32_error = true;
        break;
    case TH10_OPEN_SUCCESS:
    case TH10_OPEN_WINDOW_NOT_FOUND:
    case TH10_OPEN_OUT_OF_MEMORY:
        break;
    }

    if (json) {
        fputs("{\"error\":\"open\",\"tag\":\"", stderr);
        fputs(open_tag_name(result->tag), stderr);
        fputc('"', stderr);
        if (has_win32_error) {
            fprintf(stderr, ",\"win32_error\":%lu", (unsigned long)win32_error);
        }
        fputs("}\n", stderr);
    } else {
        fprintf(stderr, "open failed: %s", open_tag_name(result->tag));
        if (has_win32_error) {
            fprintf(stderr, " (win32 error %lu)", (unsigned long)win32_error);
        }
        fputc('\n', stderr);
        if (result->tag == TH10_OPEN_WINDOW_NOT_FOUND) {
            fputs("  hint: the game must be running; 'th10ctl windows' lists candidates\n",
                  stderr);
        }
    }
}

static bool open_session(bool json, th10_session **out) {
    th10_open_result result = th10_open();

    if (result.tag != TH10_OPEN_SUCCESS) {
        print_open_failure(&result, json);
        return false;
    }
    *out = result.value.session;
    result.value.session = NULL;
    return true;
}

static bool close_session(th10_session *session, bool json) {
    th10_close_result result = th10_close(session);

    if (result.tag == TH10_CLOSE_SUCCESS) {
        return true;
    }

    if (json) {
        fputs("{\"error\":\"close\",\"tag\":\"", stderr);
        fputs(close_tag_name(result.tag), stderr);
        fputs("\"", stderr);
        if (result.tag == TH10_CLOSE_HANDLE_FAILED) {
            fprintf(stderr, ",\"win32_error\":%lu", (unsigned long)result.value.handle_failed.win32_error);
        }
        fputs("}\n", stderr);
    } else {
        fprintf(stderr, "close failed: %s\n", close_tag_name(result.tag));
        if (result.tag == TH10_CLOSE_HANDLE_FAILED) {
            fprintf(stderr, "  win32 error %lu\n", (unsigned long)result.value.handle_failed.win32_error);
        }
    }
    return false;
}

static void print_point(const th10_point *point) {
    printf("(%.2f, %.2f)", (double)point->x, (double)point->y);
}

static void print_snapshot_human(const th10_snapshot *snapshot, bool verbose) {
    size_t index;

    printf("player=");
    print_point(&snapshot->player);
    printf(" score=%lu power=%u lives=%d game_over=%s cleared=%s\n", (unsigned long)snapshot->score,
           (unsigned)snapshot->power, (int)snapshot->lives, snapshot->game_over ? "yes" : "no",
           snapshot->cleared ? "yes" : "no");
    printf("  enemies=%zu enemy_bullets=%zu enemy_lasers=%zu resources=%zu\n",
           snapshot->enemies.size, snapshot->enemy_bullets.size, snapshot->enemy_lasers.size,
           snapshot->resources.size);

    if (!verbose) {
        return;
    }
    for (index = 0; index < snapshot->enemies.size; ++index) {
        const th10_rect *enemy = &snapshot->enemies.data[index];
        printf("    enemy[%zu] pos=(%.2f, %.2f) size=%.2f x %.2f\n", index, (double)enemy->x,
               (double)enemy->y, (double)enemy->width, (double)enemy->height);
    }
    for (index = 0; index < snapshot->enemy_bullets.size; ++index) {
        const th10_enemy_bullet *bullet = &snapshot->enemy_bullets.data[index];
        printf("    bullet[%zu] pos=(%.2f, %.2f) size=%.2f x %.2f delta=(%.2f, %.2f)\n", index,
               (double)bullet->x, (double)bullet->y, (double)bullet->width, (double)bullet->height,
               (double)bullet->dx, (double)bullet->dy);
    }
    for (index = 0; index < snapshot->enemy_lasers.size; ++index) {
        const th10_enemy_laser *laser = &snapshot->enemy_lasers.data[index];
        printf("    laser[%zu] pos=(%.2f, %.2f) size=%.2f x %.2f radian=%.4f\n", index,
               (double)laser->x, (double)laser->y, (double)laser->width, (double)laser->height,
               (double)laser->radian);
    }
    for (index = 0; index < snapshot->resources.size; ++index) {
        const th10_resource *resource = &snapshot->resources.data[index];
        printf("    resource[%zu] pos=(%.2f, %.2f) kind=%u\n", index, (double)resource->x, (double)resource->y,
               (unsigned int)resource->kind);
    }
}

static void print_snapshot_json(const th10_snapshot *snapshot) {
    size_t index;

    printf("{\"player\":[%.9g,%.9g],\"score\":%lu,\"power\":%u,\"lives\":%d,\"game_over\":%s,\"cleared\":%s,",
           (double)snapshot->player.x, (double)snapshot->player.y, (unsigned long)snapshot->score,
           (unsigned)snapshot->power, (int)snapshot->lives, snapshot->game_over ? "true" : "false",
           snapshot->cleared ? "true" : "false");

    fputs("\"enemies\":[", stdout);
    for (index = 0; index < snapshot->enemies.size; ++index) {
        const th10_rect *enemy = &snapshot->enemies.data[index];
        printf("%s[%.9g,%.9g,%.9g,%.9g]", index == 0 ? "" : ",", (double)enemy->x, (double)enemy->y,
               (double)enemy->width, (double)enemy->height);
    }
    fputs("],\"enemy_bullets\":[", stdout);
    for (index = 0; index < snapshot->enemy_bullets.size; ++index) {
        const th10_enemy_bullet *bullet = &snapshot->enemy_bullets.data[index];
        printf("%s[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]", index == 0 ? "" : ",", (double)bullet->x,
               (double)bullet->y, (double)bullet->width, (double)bullet->height, (double)bullet->dx,
               (double)bullet->dy);
    }
    fputs("],\"enemy_lasers\":[", stdout);
    for (index = 0; index < snapshot->enemy_lasers.size; ++index) {
        const th10_enemy_laser *laser = &snapshot->enemy_lasers.data[index];
        printf("%s[%.9g,%.9g,%.9g,%.9g,%.9g]", index == 0 ? "" : ",", (double)laser->x,
               (double)laser->y, (double)laser->width, (double)laser->height, (double)laser->radian);
    }
    fputs("],\"resources\":[", stdout);
    for (index = 0; index < snapshot->resources.size; ++index) {
        const th10_resource *resource = &snapshot->resources.data[index];
        printf("%s[%.9g,%.9g,%u]", index == 0 ? "" : ",", (double)resource->x, (double)resource->y,
               (unsigned int)resource->kind);
    }
    fputs("]}\n", stdout);
}

static void print_snapshot_failure(const th10_snapshot_result *result, bool json) {
    if (json) {
        fputs("{\"error\":\"snapshot\",\"tag\":\"", stderr);
        fputs(snapshot_tag_name(result->tag), stderr);
        fputc('"', stderr);
        switch (result->tag) {
        case TH10_SNAPSHOT_READ_FAILED:
            fprintf(stderr, ",\"address\":%lu,\"requested_size\":%zu,\"bytes_read\":%zu,\"win32_error\":%lu",
                    (unsigned long)result->value.read_failed.address,
                    result->value.read_failed.requested_size, result->value.read_failed.bytes_read,
                    (unsigned long)result->value.read_failed.win32_error);
            break;
        case TH10_SNAPSHOT_ALLOCATION_FAILED:
            fprintf(stderr, ",\"requested_capacity\":%zu,\"element_size\":%zu",
                    result->value.allocation_failed.requested_capacity,
                    result->value.allocation_failed.element_size);
            break;
        case TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED:
            fprintf(stderr, ",\"array\":%u,\"limit\":%zu,\"unread_node\":%zu",
                    (unsigned int)result->value.list_limit_exceeded.array, result->value.list_limit_exceeded.limit,
                    (size_t)result->value.list_limit_exceeded.unread_node);
            break;
        case TH10_SNAPSHOT_SUCCESS:
        case TH10_SNAPSHOT_INVALID_ARGUMENT:
        case TH10_SNAPSHOT_NOT_IN_GAME:
            break;
        }
        fputs("}\n", stderr);
    } else {
        fprintf(stderr, "snapshot failed: %s\n", snapshot_tag_name(result->tag));
        if (result->tag == TH10_SNAPSHOT_READ_FAILED) {
            fprintf(stderr, "  address=0x%lx requested=%zu read=%zu win32 error=%lu\n",
                    (unsigned long)result->value.read_failed.address,
                    result->value.read_failed.requested_size, result->value.read_failed.bytes_read,
                    (unsigned long)result->value.read_failed.win32_error);
        }
        if (result->tag == TH10_SNAPSHOT_LIST_LIMIT_EXCEEDED) {
            fprintf(stderr, "  array=%u limit=%zu unread node=0x%zx\n",
                    (unsigned int)result->value.list_limit_exceeded.array, result->value.list_limit_exceeded.limit,
                    (size_t)result->value.list_limit_exceeded.unread_node);
        }
        if (result->tag == TH10_SNAPSHOT_NOT_IN_GAME) {
            fputs("  hint: start a stage; the addresses are only valid in game\n", stderr);
        }
    }
}

static bool read_snapshot(th10_session *session, th10_snapshot *snapshot, bool json) {
    th10_snapshot_result result;

    result = th10_read_snapshot(session, snapshot);
    if (result.tag != TH10_SNAPSHOT_SUCCESS) {
        print_snapshot_failure(&result, json);
        return false;
    }
    return true;
}

static bool command_snapshot(th10_session *session, bool json, bool verbose) {
    th10_snapshot snapshot;
    bool ok;

    th10_snapshot_init(&snapshot);
    ok = read_snapshot(session, &snapshot, json);
    if (ok) {
        if (json) {
            print_snapshot_json(&snapshot);
        } else {
            print_snapshot_human(&snapshot, verbose);
        }
    }
    th10_snapshot_destroy(&snapshot);
    return ok;
}

static bool report_focus(const th10_focus_result *result, bool json) {
    if (result->tag == TH10_FOCUS_SUCCESS) {
        return true;
    }

    if (json) {
        fputs("{\"error\":\"focus\",\"tag\":\"", stderr);
        fputs(focus_tag_name(result->tag), stderr);
        fputs("\"", stderr);
        if (result->tag == TH10_FOCUS_PERMISSION_AND_SET_REJECTED) {
            fprintf(stderr, ",\"win32_error\":%lu",
                    (unsigned long)result->value.permission_and_set_rejected.win32_error);
        }
        fputs("}\n", stderr);
    } else {
        fprintf(stderr, "focus failed: %s\n", focus_tag_name(result->tag));
        if (result->tag == TH10_FOCUS_PERMISSION_AND_SET_REJECTED) {
            fprintf(stderr, "  win32 error %lu\n",
                    (unsigned long)result->value.permission_and_set_rejected.win32_error);
        }
    }
    return false;
}

static bool command_focus(th10_session *session, bool json) {
    th10_focus_result result;

    result = th10_focus(session);
    if (!report_focus(&result, json)) {
        return false;
    }

    if (json) {
        fputs("{\"focus\":\"success\"}\n", stdout);
    } else {
        fputs("focus: ok\n", stdout);
    }
    return true;
}

static bool command_watch(th10_session *session, int interval_ms, long count, bool json) {
    th10_snapshot snapshot;
    ULONGLONG start;
    long iteration = 0;

    th10_snapshot_init(&snapshot);
    start = GetTickCount64();
    while (count <= 0 || iteration < count) {
        const double elapsed = (double)(GetTickCount64() - start) / 1000.0;

        if (!read_snapshot(session, &snapshot, json)) {
            th10_snapshot_destroy(&snapshot);
            return false;
        }
        if (json) {
            print_snapshot_json(&snapshot);
        } else {
            printf("%7.2fs  player=(%7.2f,%7.2f)  score=%lu  power=%u  lives=%d  bullets=%zu  lasers=%zu"
                   "  enemies=%zu  resources=%zu  game_over=%s\n",
                   elapsed, (double)snapshot.player.x, (double)snapshot.player.y,
                   (unsigned long)snapshot.score, (unsigned)snapshot.power, (int)snapshot.lives,
                   snapshot.enemy_bullets.size, snapshot.enemy_lasers.size, snapshot.enemies.size,
                   snapshot.resources.size, snapshot.game_over ? "yes" : "no");
        }
        fflush(stdout);
        ++iteration;
        if (count > 0 && iteration >= count) {
            break;
        }
        Sleep((DWORD)interval_ms);

        if (InterlockedExchange(&interrupted, 0) != 0) {
            if (!json) {
                fputs("watch interrupted\n", stdout);
            }
            break;
        }
    }
    th10_snapshot_destroy(&snapshot);
    return true;
}

typedef struct window_scan {
    size_t count;
    bool json;
} window_scan;

static BOOL CALLBACK scan_window(HWND window, LPARAM parameter) {
    window_scan *scan = (window_scan *)parameter;
    char title[256];
    char process_name[260] = "";
    DWORD process_id = 0;
    HANDLE process;
    wchar_t path[32768];
    DWORD path_length = (DWORD)(sizeof(path) / sizeof(path[0]));

    if (!IsWindowVisible(window)) {
        return TRUE;
    }
    if (GetWindowTextA(window, title, (int)sizeof(title)) <= 0) {
        return TRUE;
    }
    (void)GetWindowThreadProcessId(window, &process_id);
    process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process_id);
    if (process != NULL) {
        if (QueryFullProcessImageNameW(process, 0, path, &path_length)) {
            const wchar_t *name = wcsrchr(path, L'\\');
            name = name == NULL ? path : name + 1;
            (void)WideCharToMultiByte(CP_ACP, 0, name, -1, process_name, (int)sizeof(process_name),
                                      NULL, NULL);
        }
        CloseHandle(process);
    }

    if (scan->json) {
        if (scan->count != 0) {
            putchar(',');
        }
        printf("{\"hwnd\":\"0x%llx\",\"pid\":%lu,\"process\":",
               (unsigned long long)(uintptr_t)window, (unsigned long)process_id);
        print_json_string(process_name);
        fputs(",\"title\":", stdout);
        print_json_string(title);
        putchar('}');
    } else {
        printf("  hwnd=0x%p pid=%-6lu %-16s %s\n", (void *)window, (unsigned long)process_id,
               process_name, title);
    }
    ++scan->count;
    return TRUE;
}

static bool command_windows(bool json) {
    window_scan scan = {.json = json};

    if (json) {
        putchar('[');
    } else {
        fputs("visible top level windows:\n", stdout);
    }
    if (!EnumWindows(scan_window, (LPARAM)&scan)) {
        fprintf(stderr, "EnumWindows failed (win32 error %lu)\n", (unsigned long)GetLastError());
        if (json) {
            fputs("]\n", stdout);
        }
        return false;
    }
    if (json) {
        fputs("]\n", stdout);
    } else if (scan.count == 0) {
        fputs("  (none)\n", stdout);
    }
    return true;
}

static bool to_wide(const char *text, wchar_t *output, size_t capacity) {
    return MultiByteToWideChar(CP_ACP, 0, text, -1, output, (int)capacity) != 0;
}

static bool command_launch(const char *executable, int timeout_ms, bool json) {
    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    wchar_t path[32768];
    wchar_t working_directory[32768];
    wchar_t *separator;
    ULONGLONG deadline;
    size_t length;

    if (!to_wide(executable, path, sizeof(path) / sizeof(path[0]))) {
        fprintf(stderr, "cannot convert path: %s (win32 error %lu)\n", executable,
                (unsigned long)GetLastError());
        return false;
    }
    for (length = 0; path[length] != L'\0'; ++length) {
    }
    if (length >= sizeof(working_directory) / sizeof(working_directory[0])) {
        fputs("path is too long\n", stderr);
        return false;
    }
    memcpy(working_directory, path, (length + 1) * sizeof(wchar_t));
    separator = wcsrchr(working_directory, L'\\');
    if (separator != NULL) {
        *separator = L'\0';
    } else {
        working_directory[0] = L'.';
        working_directory[1] = L'\0';
    }

    ZeroMemory(&startup, sizeof(startup));
    ZeroMemory(&process, sizeof(process));
    startup.cb = sizeof(startup);
    if (!CreateProcessW(path, NULL, NULL, NULL, FALSE, 0, NULL, working_directory, &startup,
                        &process)) {
        fprintf(stderr, "CreateProcess failed for %s (win32 error %lu)\n", executable,
                (unsigned long)GetLastError());
        return false;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);

    deadline = GetTickCount64() + (ULONGLONG)timeout_ms;
    while (GetTickCount64() < deadline) {
        th10_open_result result = th10_open();

        if (result.tag == TH10_OPEN_SUCCESS) {
            if (json) {
                fputs("{\"launch\":\"success\",\"executable\":", stdout);
                print_json_string(executable);
                fputs("}\n", stdout);
            } else {
                printf("launched %s and attached\n", executable);
            }
            return close_session(result.value.session, json);
        }
        Sleep(250);
    }
    fprintf(stderr, "no th10 window appeared within %d ms\n", timeout_ms);
    return false;
}

/* Reports the screen the game is on, read from its own state words. */
static bool command_state(th10_session *session, bool json) {
    th10_state state;

    state = th10_read_state(session);
    if (json) {
        printf("{\"state\":\"%s\"}\n", state_name(state));
    } else {
        printf("state: %s\n", state_name(state));
    }
    return state != TH10_STATE_UNKNOWN;
}

/* Reports the family of screen the game is on: one read of one word, no waiting,
 * and the cheap way to ask whether keys would land on a stage at all. */
static bool command_scene(th10_session *session, bool json) {
    th10_scene scene;

    scene = th10_read_scene(session);
    if (json) {
        printf("{\"scene\":\"%s\"}\n", scene_name(scene));
    } else {
        printf("scene: %s\n", scene_name(scene));
    }
    return scene != TH10_SCENE_UNKNOWN;
}

/* parse_long() is defined with the other argument helpers further down; the one
 * command that parses its number this early is `screen`. */
static bool parse_long(const char *text, long minimum, long maximum, long *out);

/* Only a READ_FAILED tag carries memory diagnostics. */
static bool report_read_failure(const char *command, const th10_read_failure *failure, bool json) {
    if (json) {
        fprintf(stderr, "{\"error\":\"%s\"}\n", command);
    } else if (failure != NULL) {
        fprintf(stderr,
                "%s failed: ReadProcessMemory at 0x%llx requested %zu bytes, read %zu "
                "(Win32 error %lu)\n",
                command, (unsigned long long)failure->address, failure->requested_size,
                failure->bytes_read, (unsigned long)failure->win32_error);
    } else {
        fprintf(stderr, "%s failed: invalid session or result\n", command);
    }
    return false;
}

static bool report_write_failure(th10_write_result result, bool json) {
    if (json) {
        fputs("{\"error\":\"screen\"}\n", stderr);
        return false;
    }
    switch (result.tag) {
    case TH10_WRITE_UNSUPPORTED_SCREEN:
        fputs("screen failed: the screen the game is driving keeps no cursor\n", stderr);
        return false;
    case TH10_WRITE_INVALID_ARGUMENT:
        fprintf(stderr, "screen failed: entry %d is outside the cursor's range 0..%d\n",
                (int)result.value.invalid_argument.entry,
                (int)result.value.invalid_argument.count - 1);
        return false;
    case TH10_WRITE_READ_FAILED:
        return report_read_failure("screen", &result.value.read_failed, json);
    case TH10_WRITE_FAILED:
        fprintf(stderr,
                "screen failed: WriteProcessMemory at 0x%llx requested %zu bytes, wrote %zu "
                "(Win32 error %lu)\n",
                (unsigned long long)result.value.write_failed.address,
                result.value.write_failed.requested_size, result.value.write_failed.bytes_written,
                (unsigned long)result.value.write_failed.win32_error);
        return false;
    case TH10_WRITE_INVALID_SESSION:
    case TH10_WRITE_SUCCESS:
        break;
    }
    fputs("screen failed: invalid session or result\n", stderr);
    return false;
}

/* Reports which screen the game is driving and that screen's cursor: the read
 * that tells the ending's menu from the Score Ranking name entry behind it, and
 * the only one that says where either screen's highlight sits.
 *
 * Given a cursor it moves that cursor instead of reporting it, which is the write
 * side of the same field: `screen 90` highlights 終 on the name entry, and one
 * `hold shoot` after it writes the record - the eighteen presses the grid would
 * otherwise cost are not needed, and neither is the foreground. */
static bool command_screen(th10_session *session, const char *cursor_text, bool json) {
    th10_screen_result result;
    const char *screen;

    if (cursor_text != NULL) {
        th10_write_result written;
        long entry = 0;

        if (!parse_long(cursor_text, 0, 0x7FFFFFFF, &entry)) {
            fprintf(stderr, "screen: '%s' is not a cursor position\n", cursor_text);
            return false;
        }
        written = th10_write_screen_cursor(session, (int32_t)entry);
        if (written.tag != TH10_WRITE_SUCCESS) {
            return report_write_failure(written, json);
        }
    }
    result = th10_read_screen(session);
    switch (result.tag) {
    case TH10_SCREEN_SUCCESS:
        screen = screen_kind_name(result.value.state.kind);
        if (json) {
            printf("{\"screen\":\"%s\",\"cursor\":%d}\n", screen, (int)result.value.state.cursor);
        }
        else {
            printf("screen: %s cursor=%d\n", screen, (int)result.value.state.cursor);
        }
        return true;
    case TH10_SCREEN_READ_FAILED:
        return report_read_failure("screen", &result.value.read_failed, json);
    case TH10_SCREEN_INVALID_SESSION:
        break;
    }
    return report_read_failure("screen", NULL, json);
}

/* Reports the stage frame counter, the game's own clock: it advances while a
 * stage is playing and freezes while it is paused. Read twice, it tells "the
 * game moved" from "the game stopped" - which is a different question from "the
 * pause menu is up", and the one `state` answers without waiting. */
static bool command_frames(th10_session *session, bool json) {
    th10_frames_result result;
    uint32_t frames;

    result = th10_read_stage_frames(session);
    switch (result.tag) {
    case TH10_FRAMES_SUCCESS:
        frames = result.value.frames;
        if (json) {
            printf("{\"frames\":%lu}\n", (unsigned long)frames);
        }
        else {
            printf("frames: %lu\n", (unsigned long)frames);
        }
        return true;
    case TH10_FRAMES_READ_FAILED:
        return report_read_failure("frames", &result.value.read_failed, json);
    case TH10_FRAMES_INVALID_SESSION:
        break;
    }
    return report_read_failure("frames", NULL, json);
}

static bool command_info(bool json) {
    if (json) {
        fputs("{\"attached\":true}\n", stdout);
    } else {
        fputs("attached to the game window\n", stdout);
    }
    return true;
}

/* Capturing needs neither the focus nor the foreground: PrintWindow makes the
 * window draw itself, so the game can stay in the background while we look at
 * it. This is why the command deliberately does not call th10_focus. */
static bool command_capture(th10_session *session, const char *path, bool json) {
    th10_capture_result result;
    wchar_t wide[32768];

    if (path == NULL || *path == '\0') {
        path = "th10_capture.bmp";
    }
    if (!to_wide(path, wide, sizeof(wide) / sizeof(wide[0]))) {
        fprintf(stderr, "shot: cannot convert path '%s' (win32 error %lu)\n", path,
                (unsigned long)GetLastError());
        return false;
    }

    result = th10_capture(session, wide);
    if (result.tag != TH10_CAPTURE_SUCCESS) {
        if (json) {
            fputs("{\"error\":\"capture\",\"tag\":\"", stderr);
            fputs(capture_tag_name(result.tag), stderr);
            fputs("\"", stderr);
            if (result.win32_error != 0) {
                fprintf(stderr, ",\"win32_error\":%lu", (unsigned long)result.win32_error);
            }
            fputs("}\n", stderr);
        } else {
            fprintf(stderr, "capture failed: %s\n", capture_tag_name(result.tag));
            if (result.win32_error != 0) {
                fprintf(stderr, "  win32 error %lu\n", (unsigned long)result.win32_error);
            }
        }
        return false;
    }

    if (json) {
        fputs("{\"capture\":\"success\",\"path\":", stdout);
        print_json_string(path);
        printf(",\"width\":%lu,\"height\":%lu}\n", (unsigned long)result.width,
               (unsigned long)result.height);
    } else {
        printf("captured %lux%lu -> %s\n", (unsigned long)result.width, (unsigned long)result.height,
               path);
    }
    return true;
}

static bool command_input(th10_session *session, input_backend backend, uint32_t mask, bool json) {
    th10_input_result result;
    th10_focus_result focus_result;
    char actions[128];
    const char *backend_name = input_backend_name(backend);

    if (backend == INPUT_BACKEND_BACKGROUND) {
        /* The in-process bridge feeds the word after DirectInput and joystick state
         * have been combined, so this command neither foregrounds the game nor sends
         * keys to the desktop. Repeated calls keep the bridge and refresh its lease. */
        result = th10_enable_background_input(session);
        if (result.tag != TH10_INPUT_SUCCESS) {
            goto input_failed;
        }
    } else {
        /* Foreground input is an explicit compatibility path. It intentionally
         * takes focus before th10_set_input() sends virtual keys to the desktop. */
        focus_result = th10_focus(session);
        if (!report_focus(&focus_result, json)) {
            return false;
        }
    }
    result = th10_set_input(session, mask);
    if (result.tag != TH10_INPUT_SUCCESS) {
input_failed:
        if (json) {
            fputs("{\"error\":\"input\",\"tag\":\"", stderr);
            fputs(input_tag_name(result.tag), stderr);
            fputs("\"", stderr);
            if (result.tag == TH10_INPUT_UNSUPPORTED_ACTION) {
                fprintf(stderr, ",\"unsupported_bits\":%lu",
                        (unsigned long)result.value.unsupported_action.unsupported_bits);
            }
            if (result.tag == TH10_INPUT_SEND_FAILED) {
                fprintf(stderr, ",\"requested_count\":%lu,\"inserted_count\":%lu,\"win32_error\":%lu",
                        (unsigned long)result.value.send_failed.requested_count,
                        (unsigned long)result.value.send_failed.inserted_count,
                        (unsigned long)result.value.send_failed.win32_error);
            }
            if (result.tag == TH10_INPUT_BRIDGE_FAILED) {
                fprintf(stderr, ",\"operation\":%u,\"win32_error\":%lu",
                        (unsigned int)result.value.bridge_failed.operation,
                        (unsigned long)result.value.bridge_failed.win32_error);
            }
            fputs("}\n", stderr);
        } else {
            fprintf(stderr, "input failed: %s\n", input_tag_name(result.tag));
            if (result.tag == TH10_INPUT_UNSUPPORTED_ACTION) {
                fprintf(stderr, "  unsupported bits 0x%lx\n",
                        (unsigned long)result.value.unsupported_action.unsupported_bits);
            }
            if (result.tag == TH10_INPUT_SEND_FAILED) {
                fprintf(stderr, "  requested=%lu inserted=%lu win32 error=%lu\n",
                        (unsigned long)result.value.send_failed.requested_count,
                        (unsigned long)result.value.send_failed.inserted_count,
                        (unsigned long)result.value.send_failed.win32_error);
            }
            if (result.tag == TH10_INPUT_BRIDGE_FAILED) {
                fprintf(stderr, "  operation=%u win32 error=%lu\n",
                        (unsigned int)result.value.bridge_failed.operation,
                        (unsigned long)result.value.bridge_failed.win32_error);
            }
        }
        return false;
    }

    format_actions(mask, actions, sizeof(actions));
    if (json) {
        printf("{\"input\":\"success\",\"backend\":\"%s\",\"mask\":%lu,"
               "\"actions\":\"%s\"}\n",
               backend_name, (unsigned long)mask, actions);
    } else {
        printf("input (%s): %s\n", backend_name, actions);
    }
    return true;
}

static char *next_token(char **cursor) {
    char *start = *cursor;
    char *end;

    while (*start == ' ' || *start == '\t') {
        ++start;
    }
    if (*start == '\0') {
        *cursor = start;
        return NULL;
    }
    end = start;
    while (*end != '\0' && *end != ' ' && *end != '\t') {
        ++end;
    }
    if (*end == '\0') {
        *cursor = end;
    } else {
        *end = '\0';
        *cursor = end + 1;
    }
    return start;
}

static bool parse_action_spec(const char *spec, uint32_t *out, char *error, size_t error_size) {
    char buffer[256];
    char *cursor;
    char *token;
    uint32_t mask = 0;
    bool absolute_started = false;
    size_t index;

    if (strlen(spec) >= sizeof(buffer)) {
        (void)snprintf(error, error_size, "spec is too long");
        return false;
    }
    memcpy(buffer, spec, strlen(spec) + 1);
    for (index = 0; buffer[index] != '\0'; ++index) {
        if (buffer[index] == ',') {
            buffer[index] = ' ';
        }
    }

    cursor = buffer;
    while ((token = next_token(&cursor)) != NULL) {
        const char *name = token;
        uint32_t value = 0;
        bool known = false;
        int sign = 0;

        if (*name == '+') {
            sign = 1;
            ++name;
        } else if (*name == '-') {
            sign = -1;
            ++name;
        }

        if (strcmp(name, "none") == 0) {
            if (sign != 0) {
                (void)snprintf(error, error_size, "'%s' cannot take a '+' or '-' prefix", name);
                return false;
            }
            if (!absolute_started) {
                absolute_started = true;
                mask = 0;
            }
            continue;
        }

        for (index = 0; index < ACTION_COUNT; ++index) {
            if (strcmp(name, ACTIONS[index].name) == 0) {
                value = ACTIONS[index].value;
                known = true;
                break;
            }
        }
        if (!known) {
            char *end = NULL;
            unsigned long number;

            errno = 0;
            number = strtoul(name, &end, 0);
            if (end != name && end != NULL && *end == '\0' && errno == 0) {
                value = (uint32_t)number;
                known = true;
            }
        }
        if (!known) {
            (void)snprintf(error, error_size, "unknown action '%s'", token);
            return false;
        }

        if (sign == 0) {
            if (!absolute_started) {
                absolute_started = true;
                mask = 0;
            }
            mask |= value;
        } else if (sign > 0) {
            mask |= value;
        } else {
            mask &= ~value;
        }
    }

    *out = mask;
    return true;
}

/* Keep press and release in the same process so command startup time cannot
 * change how long the game sees the keys down. */
static int command_hold(th10_session *session, input_backend backend, uint32_t mask, int duration_ms, bool json) {
    char actions[128];
    int remaining_ms;
    int refresh_ms;
    th10_input_result result;

    if (!command_input(session, backend, mask, json)) {
        return 1;
    }
    format_actions(mask, actions, sizeof(actions));
    remaining_ms = duration_ms;
    refresh_ms = 1000;
    while (remaining_ms > 0) {
        int slice_ms = remaining_ms > 100 ? 100 : remaining_ms;

        if (slice_ms > refresh_ms) {
            slice_ms = refresh_ms;
        }
        Sleep((DWORD)slice_ms);
        remaining_ms -= slice_ms;
        refresh_ms -= slice_ms;
        if (InterlockedExchange(&interrupted, 0) != 0) {
            const bool released = command_input(session, backend, TH10_ACTION_NONE, json);

            if (!json) {
                fputs("hold interrupted\n", stderr);
            }
            return released ? 130 : 1;
        }
        if (remaining_ms > 0 && refresh_ms == 0) {
            if (backend == INPUT_BACKEND_FOREGROUND) {
                th10_focus_result focus_result = th10_focus(session);

                if (!report_focus(&focus_result, json)) {
                    (void)command_input(session, backend, TH10_ACTION_NONE, json);
                    return 1;
                }
            }
            result = th10_set_input(session, mask);
            if (result.tag != TH10_INPUT_SUCCESS) {
                fprintf(stderr, "input lease refresh failed: %s\n", input_tag_name(result.tag));
                (void)command_input(session, backend, TH10_ACTION_NONE, json);
                return 1;
            }
            refresh_ms = 1000;
        }
    }
    if (!json) {
        printf("held %s for %d ms\n", actions, duration_ms);
    }
    return command_input(session, backend, TH10_ACTION_NONE, json) ? 0 : 1;
}

static bool parse_long(const char *text, long minimum, long maximum, long *out) {
    char *end = NULL;
    long value;

    errno = 0;
    value = strtol(text, &end, 0);
    if (end == text || end == NULL || *end != '\0' || errno != 0) {
        return false;
    }
    if (value < minimum || value > maximum) {
        return false;
    }
    *out = value;
    return true;
}

static BOOL WINAPI console_control_handler(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
        InterlockedExchange(&interrupted, 1);
        return TRUE;
    }
    return FALSE;
}

int main(int argc, char **argv) {
    bool json = false;
    bool verbose = false;
    input_backend backend = INPUT_BACKEND_BACKGROUND;
    th10_session *session = NULL;
    int index = 1;
    const char *command;
    int status;

    while (index < argc && argv[index][0] == '-') {
        if (strcmp(argv[index], "-j") == 0 || strcmp(argv[index], "--json") == 0) {
            json = true;
        } else if (strcmp(argv[index], "-v") == 0 || strcmp(argv[index], "--verbose") == 0) {
            verbose = true;
        } else if (strcmp(argv[index], "--input-backend") == 0) {
            if (index + 1 >= argc) {
                fputs("--input-backend: expected 'background' or 'foreground'\n", stderr);
                return 2;
            }
            ++index;
            if (strcmp(argv[index], "background") == 0) {
                backend = INPUT_BACKEND_BACKGROUND;
            } else if (strcmp(argv[index], "foreground") == 0) {
                backend = INPUT_BACKEND_FOREGROUND;
            } else {
                fprintf(stderr, "--input-backend: unknown backend '%s'\n", argv[index]);
                return 2;
            }
        } else if (strcmp(argv[index], "-h") == 0 || strcmp(argv[index], "--help") == 0) {
            print_usage(backend);
            return 0;
        } else {
            fprintf(stderr, "unknown option '%s'\n\n", argv[index]);
            print_usage(backend);
            return 2;
        }
        ++index;
    }

    if (index >= argc) {
        print_usage(backend);
        return 2;
    }

    command = argv[index++];
    if (strcmp(command, "help") == 0) {
        print_usage(backend);
        return 0;
    }
    if (strcmp(command, "snapshot") == 0) {
        status = open_session(json, &session) && command_snapshot(session, json, verbose) ? 0 : 1;
    } else if (strcmp(command, "focus") == 0) {
        status = open_session(json, &session) && command_focus(session, json) ? 0 : 1;
    } else if (strcmp(command, "info") == 0) {
        status = open_session(json, &session) && command_info(json) ? 0 : 1;
    } else if (strcmp(command, "scene") == 0) {
        status = open_session(json, &session) && command_scene(session, json) ? 0 : 1;
    } else if (strcmp(command, "state") == 0) {
        status = open_session(json, &session) && command_state(session, json) ? 0 : 1;
    } else if (strcmp(command, "screen") == 0) {
        status = open_session(json, &session) &&
                 command_screen(session, index < argc ? argv[index] : NULL, json) ? 0 : 1;
    } else if (strcmp(command, "frames") == 0) {
        status = open_session(json, &session) && command_frames(session, json) ? 0 : 1;
    } else if (strcmp(command, "shot") == 0) {
        status = open_session(json, &session) &&
                 command_capture(session, index < argc ? argv[index] : NULL, json) ? 0 : 1;
    } else if (strcmp(command, "windows") == 0) {
        return command_windows(json) ? 0 : 1;
    } else if (strcmp(command, "launch") == 0) {
        long timeout_ms = 30000;

        if (index >= argc) {
            fprintf(stderr, "launch: expected the path to th10.exe\n");
            return 2;
        }
        if (index + 1 < argc && !parse_long(argv[index + 1], 1, 600000, &timeout_ms)) {
            fprintf(stderr, "launch: bad timeout '%s'\n", argv[index + 1]);
            return 2;
        }
        return command_launch(argv[index], (int)timeout_ms, json) ? 0 : 1;
    } else if (strcmp(command, "watch") == 0) {
        long interval_ms = 100;
        long count = 10; /* a run that never ends is a trap for callers */

        if (index < argc && !parse_long(argv[index], 1, 60000, &interval_ms)) {
            fprintf(stderr, "watch: bad interval '%s'\n", argv[index]);
            return 2;
        }
        if (index + 1 < argc && !parse_long(argv[index + 1], 0, 1000000, &count)) {
            fprintf(stderr, "watch: bad count '%s'\n", argv[index + 1]);
            return 2;
        }
        (void)SetConsoleCtrlHandler(console_control_handler, TRUE);
        status = open_session(json, &session) && command_watch(session, (int)interval_ms, count, json) ? 0 : 1;
    } else if (strcmp(command, "hold") == 0) {
        char error[128];
        uint32_t mask = 0;
        DWORD handler_error;
        long duration_ms = 0;

        if (index >= argc) {
            fputs("hold: expected an action spec, e.g. 'hold \"shoot focus\" 500'\n", stderr);
            return 2;
        }
        if (index + 1 >= argc || !parse_long(argv[index + 1], 1, 600000, &duration_ms)) {
            fputs("hold: expected a duration in milliseconds, e.g. 'hold left 300'\n", stderr);
            return 2;
        }
        if (!parse_action_spec(argv[index], &mask, error, sizeof(error))) {
            fprintf(stderr, "hold: %s\n", error);
            return 1;
        }
        if (!SetConsoleCtrlHandler(console_control_handler, TRUE)) {
            handler_error = GetLastError();
            if (json) {
                fprintf(stderr,
                        "{\"error\":\"console_control_handler\",\"win32_error\":%lu}\n",
                        (unsigned long)handler_error);
            } else {
                fprintf(stderr, "hold: could not install interrupt handler (win32 error %lu)\n",
                        (unsigned long)handler_error);
            }
            return 1;
        }
        if (!open_session(json, &session)) {
            return 1;
        }
        status = command_hold(session, backend, mask, (int)duration_ms, json);
    } else if (strcmp(command, "input") == 0) {
        fprintf(stderr,
                "input: a one-shot process cannot hold an action down because th10_close()\n"
                "       releases every key on exit; use 'hold <spec> <ms>' instead, which\n"
                "       presses, waits, and releases inside the same process\n");
        return 2;
    } else {
        fprintf(stderr, "unknown command '%s'\n\n", command);
        print_usage(backend);
        return 2;
    }

    if (session != NULL && !close_session(session, json)) {
        return 1;
    }
    return status;
}
