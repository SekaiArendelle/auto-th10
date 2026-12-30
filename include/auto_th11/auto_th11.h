#ifndef AUTO_TH11_AUTO_TH11_H
#define AUTO_TH11_AUTO_TH11_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Verified TH11 1.00a process and optional keyboard attachment. Use on one thread. */
typedef struct th11_session th11_session;

/** @brief Only the matching detail in th11_result is valid. */
typedef enum {
    TH11_OK, /**< Success. */
    TH11_INVALID_ARGUMENT, /**< Null output or unsupported action bits. */
    TH11_INVALID_SESSION, /**< Missing session. */
    TH11_NO_MEMORY, /**< Allocation failed. */
    TH11_NOT_FOUND, /**< No accessible supported window. */
    TH11_WIN32_ERROR, /**< See win32_error. */
    TH11_NOT_LOADED, /**< Stage manager not present. */
    TH11_INVALID_DATA, /**< Invalid game data; see message. */
    TH11_UNSUPPORTED_LASER, /**< Unknown layout; see laser_type. */
    TH11_INPUT_UNAVAILABLE, /**< Input precondition failed; see message. */
    TH11_DETACH_FAILED /**< Attachment retained; retry stop before destruction. */
} th11_result_tag;

/** @brief Operation result. Messages are static and never owned by the caller. */
typedef struct {
    th11_result_tag tag; /**< Outcome. */

    union {
        uint32_t win32_error; /**< GetLastError at the failing operation. */
        uint32_t laser_type; /**< Unrecognized laser vtable. */
        const char *message; /**< Data or input diagnostic. */
    } value;
} th11_result;

/** @brief Input bits, combinable in th11_set_input. */
typedef enum {
    TH11_LEFT = 1u << 0, /**< Left key. */
    TH11_RIGHT = 1u << 1, /**< Right key. */
    TH11_UP = 1u << 2, /**< Up key. */
    TH11_DOWN = 1u << 3, /**< Down key. */
    TH11_SHOOT = 1u << 4, /**< Z key. */
    TH11_FOCUS = 1u << 5, /**< Shift key. */
    TH11_BOMB = 1u << 6, /**< X key. */
    TH11_ESCAPE = 1u << 7, /**< Escape key. */
} th11_action;

/** @brief Lightweight scene poll, including during loading. */
typedef struct {
    int clock; /**< Stage frame counter. */
    int lives; /**< Negative at game over. */
    int stage; /**< One-based stage number during play. */
    bool loaded; /**< Both menu and player exist. */
    int menu; /**< Only when loaded: 0 playing, 3 paused. */
    int cursor; /**< Zero-based menu row when loaded. */
    bool cleared; /**< Set after clearing the final stage of the current run. */
} th11_status;

/** @brief Player contact is independent of the target for player shots. */
typedef enum {
    TH11_CONTACT_DISABLED, /**< No current contact test. */
    TH11_CONTACT_CIRCLE, /**< Uses contact_radius. */
    TH11_CONTACT_CUSTOM /**< Game callback; shape unknown. */
} th11_contact_kind;

/** @brief Enemy shot target and contact dispatch. */
typedef struct {
    float x, y; /**< Centre. */
    float width, height; /**< Full shot target dimensions. */
    th11_contact_kind contact; /**< Current contact path. */
    float contact_radius; /**< Valid only for ordinary circular contact. */
    uint32_t flags; /**< Native enemy flags. */
    int contact_timer; /**< Positive suppresses contact. */
} th11_enemy;

/** @brief Collision-enabled, live enemy bullet. */
typedef struct {
    float x, y; /**< Centre. */
    float width, height; /**< Full extents; diameter for circles. */
    float dx, dy; /**< Displacement per frame. */
    bool circular; /**< Shape is not implied by equal dimensions. */
    uint8_t flags; /**< Low byte of slot flags. */
} th11_bullet;

/** @brief Uncollected item. */
typedef struct {
    float x, y; /**< Current position. */
    int kind; /**< Native item ID, not a projected effect. */
} th11_item;

/** @brief Visible straight segment, including warnings but excluding fades. */
typedef struct {
    float x, y; /**< Origin. */
    float width, length; /**< Raw current dimensions, not projected collision extents. */
    float angle; /**< Radians. */
    bool timed; /**< False for moving lines. */
    uint32_t phase; /**< Timed only: 3 warns, 4 and 2 test contact. */
    uint32_t track; /**< Line identity for adjacent observations only; storage can be reused. */
    int32_t timer; /**< Timed phase counter or moving lifetime counter; native speed-scaled ticks. */
    int32_t warning, widening, active; /**< Timed phase durations in frames. */
    float growth, max_length, target_width; /**< Extension per frame, cap, and timed full raw width. */
    float dx, dy; /**< Moving translation per frame after extension, scaled by native game speed. */
} th11_laser;

/** @brief Snapshot-owned enemy storage. */
typedef struct {
    th11_enemy *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th11_enemy_array;

/** @brief Snapshot-owned bullet storage. */
typedef struct {
    th11_bullet *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th11_bullet_array;

/** @brief Snapshot-owned item storage. */
typedef struct {
    th11_item *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th11_item_array;

/** @brief Snapshot-owned laser storage. */
typedef struct {
    th11_laser *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th11_laser_array;

/** @brief Caller-owned reusable snapshot. Do not shallow-copy its storage. */
typedef struct {
    uint32_t score; /**< Native score in tens of points. */
    int power, max_power, power_unit; /**< Raw current, maximum and one bomb cost. */
    float x, y; /**< Player position. */
    int speed, focus_speed; /**< Units of 1/128 pixel per frame. */
    int player_state, state_timer; /**< State 4 with timer 0 through 7 permits rescue. */
    int invulnerability; /**< Raw protection timer. */
    int bomb_active, normal_block; /**< Missing managers conservatively block requests. */
    th11_enemy_array enemies; /**< Shot targets. */
    th11_bullet_array bullets; /**< Damaging projectiles. */
    th11_item_array items; /**< Drops. */
    th11_laser_array lasers; /**< Straight lasers. */
} th11_snapshot;

/** @brief Open the first verified window. On failure *out is null. */
th11_result th11_open(th11_session **out);
/** @brief Destroy once, accepting null. Stop input first to handle detach errors.
 * @note If detach still fails, the exclusive lease is held until runtime teardown.
 */
void th11_close(th11_session *session);
/** @brief Attach the calling thread to the game's keyboard queue exclusively.
 * @return TH11_DETACH_FAILED if setup failed and rollback requires a th11_stop retry.
 */
th11_result th11_start(th11_session *session);
/** @brief Apply action bits on the attaching thread. Zero releases all actions. */
th11_result th11_set_input(th11_session *session, unsigned mask);
/** @brief Detach if active. Retry on TH11_DETACH_FAILED before closing. */
th11_result th11_stop(th11_session *session);
/** @brief Read scene state without attaching input. */
th11_result th11_read_status(const th11_session *session, th11_status *out);
/** @brief Initialize fresh snapshot storage before first use. */
void th11_snapshot_init(th11_snapshot *snapshot);
/** @brief Invalidate observations while retaining array capacities. */
void th11_snapshot_clear(th11_snapshot *snapshot);
/** @brief Release all arrays. Safe to repeat on initialized storage. */
void th11_snapshot_destroy(th11_snapshot *snapshot);
/** @brief Replace an initialized snapshot. Failure leaves it empty and reusable.
 * @note Reads are not atomic. Compare status before and after for a stable frame.
 */
th11_result th11_read_snapshot(const th11_session *session, th11_snapshot *out);

#ifdef __cplusplus
}
#endif
#endif
