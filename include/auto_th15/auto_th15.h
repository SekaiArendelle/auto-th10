#ifndef AUTO_TH15_AUTO_TH15_H
#define AUTO_TH15_AUTO_TH15_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Verified TH15 1.00b process and optional keyboard attachment. Use on one thread. */
typedef struct th15_session th15_session;

/** @brief Only the matching detail in th15_result is valid. */
typedef enum {
    TH15_OK, /**< Success. */
    TH15_INVALID_ARGUMENT, /**< Null output or unsupported action bits. */
    TH15_INVALID_SESSION, /**< Missing session. */
    TH15_NO_MEMORY, /**< Allocation failed. */
    TH15_NOT_FOUND, /**< No accessible supported window. */
    TH15_WIN32_ERROR, /**< See win32_error. */
    TH15_NOT_LOADED, /**< Stage manager not present. */
    TH15_INVALID_DATA, /**< Invalid game data; see message. */
    TH15_INPUT_UNAVAILABLE, /**< Input precondition failed; see message. */
} th15_result_tag;

/** @brief Operation result. Messages are static and never owned by the caller. */
typedef struct {
    th15_result_tag tag; /**< Outcome. */

    union {
        uint32_t win32_error; /**< GetLastError at the failing operation. */
        const char *message; /**< Data or input diagnostic. */
    } value;
} th15_result;

/** @brief Input bits, combinable in th15_set_input. */
typedef enum {
    TH15_LEFT = 1u << 0, /**< Left key. */
    TH15_RIGHT = 1u << 1, /**< Right key. */
    TH15_UP = 1u << 2, /**< Up key. */
    TH15_DOWN = 1u << 3, /**< Down key. */
    TH15_SHOOT = 1u << 4, /**< Z key. */
    TH15_FOCUS = 1u << 5, /**< Shift key. */
    TH15_BOMB = 1u << 6, /**< X key. */
    TH15_ESCAPE = 1u << 7, /**< Escape key. */
} th15_action;

/** @brief Lightweight scene poll, including during loading. */
typedef struct {
    int clock; /**< Stage frame counter. */
    int stage; /**< One-based stage during play. */
    int chapter; /**< Native chapter index. */
    int difficulty; /**< Native difficulty (0 on Easy). */
    unsigned mode; /**< Run flags masked by 0x300; 0x100 observed in Pointdevice. */
    bool loaded; /**< Menu and player are present. */
    int menu; /**< When loaded: 0 in stage, 1 pause family. */
    int page; /**< Pause substate; 6 is the interactive list. */
    int cursor; /**< Zero-based pause row. */
} th15_status;

/** @brief Target accepted by the game's homing filter, not a contact hitbox. */
typedef struct {
    float x, y; /**< Stage coordinates. */
    uint32_t flags; /**< Native enemy flags. */
} th15_enemy;

/** @brief Native enemy contact test; does not account for player immunity. */
typedef enum {
    TH15_CONTACT_CIRCLE, /**< X extent / 2 is the enemy's circle collision parameter. */
    TH15_CONTACT_ORIENTED_BOX, /**< Raw box extents; orientation is not captured. */
    TH15_CONTACT_CUSTOM, /**< Native callback controls the shape; geometry is unknown. */
} th15_contact_shape;

/** @brief Enemy eligible for contact damage, independently of targeting. */
typedef struct {
    float x, y; /**< Enemy centre. */
    float size_x, size_y; /**< Native full extents (zero for custom callbacks). */
    th15_contact_shape shape; /**< Native collision path. */
} th15_contact;

/** @brief Projectile with collision enabled, including spawning bullets. */
typedef struct {
    float x, y; /**< Centre. */
    float dx, dy; /**< Native velocity before spawn slowdown. */
    float size_x, size_y; /**< Scaled collision parameters; full extents for rectangles, X parameter for circles. */
    uint32_t flags; /**< Bit 0x10 denotes a circle. */
    int state; /**< 1 moving, 2 spawning. */
    int timer; /**< Native state timer. */
    bool hit_test_enabled; /**< Bullet-side hit test enabled at the sampled state, before player immunity. */
} th15_bullet;

/** @brief Active item, including items traveling toward the player. */
typedef struct {
    float x, y; /**< Stage coordinates. */
    uint32_t kind; /**< Native item kind (1 small power, 2 point, 3 large power). */
    uint32_t state; /**< Native state; 3 is auto-collection, 4 is local attraction. */
} th15_item;

/** @brief Snapshot-owned enemy storage. */
typedef struct {
    th15_enemy *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th15_enemy_array;

/** @brief Snapshot-owned bullet storage. */
typedef struct {
    th15_bullet *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th15_bullet_array;

/** @brief Source type of a native laser collision rectangle. */
typedef enum {
    TH15_LASER_LINE, /**< Straight moving laser. */
    TH15_LASER_INFINITE, /**< Timed laser that opens and closes. */
    TH15_LASER_CURVE, /**< One rectangle from a segmented curve. */
} th15_laser_kind;

/** @brief Laser-side collision geometry, without player extents or immunity. */
typedef struct {
    float x, y; /**< Rectangle start, not midpoint. */
    float angle; /**< Direction in radians, with positive Y down. */
    float length, width; /**< Full length and width passed to the native hit test. */
    uint32_t id; /**< Native ID, shared by segments of one curve. */
    th15_laser_kind kind; /**< Native source type. */
    uint32_t track; /**< Live line/infinite slot, not a persistent ID. Zero for curves. */
    int age; /**< Line age in ticks, for detecting slot reuse. */
    float growth, max_length; /**< Line hit length gain per tick and extension limit. */
    float dx, dy; /**< Native translation per tick once extension finishes. */
    float growth_inset; /**< Origin shift per unit of hit length gained. */
    int phase; /**< Infinite: 3 warning, 4 ramp, 2 active, 5 non-colliding fade. Otherwise zero. */
    int timer; /**< Infinite integer phase clock, advanced after the last collision test. */
    float phase_time; /**< Infinite float phase clock used for width interpolation. */
    int warning, widening, active, fade; /**< Infinite per-phase thresholds, not cumulative deadlines. */
    float full_width, raw_width; /**< Infinite native target/current visual widths, before collision reduction. */
    float clock_rate; /**< Sampled game speed; future clock changes are not predicted. */
} th15_laser;

/** @brief Snapshot-owned laser rectangle storage. */
typedef struct {
    th15_laser *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries, not a count of native laser objects. */
    size_t capacity; /**< Allocated entries. */
} th15_laser_array;

/** @brief Snapshot-owned item storage. */
typedef struct {
    th15_item *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th15_item_array;

/** @brief Snapshot-owned contact storage. */
typedef struct {
    th15_contact *data; /**< Borrowed until clear, read or destroy. */
    size_t size; /**< Valid entries. */
    size_t capacity; /**< Allocated entries. */
} th15_contact_array;

/** @brief Partial stage sample. Does not resolve oriented/custom enemy contact geometry. */
typedef struct {
    float x, y; /**< Player centre in stage coordinates. */
    float base_radius; /**< Unmodified player hit parameter. */
    uint32_t score; /**< Tens of points. */
    int power, max_power; /**< Hundredths. */
    int lives; /**< Native count, not usable lives in Pointdevice. */
    int bombs; /**< Spell card stock. */
    int player_state; /**< Native action state: 1 normal, 4 hit pending, 2 death. */
    int state_age; /**< Current tick of the native player state timer. */
    int invulnerability; /**< Native collision immunity countdown, not the rescue timer. */
    bool bomb_gate; /**< Engine bomb check, excluding player state and stock. */
    th15_enemy_array enemies; /**< Aim targets. */
    th15_contact_array contacts; /**< Enemy contact candidates. */
    th15_bullet_array bullets; /**< Enemy projectiles. */
    th15_laser_array lasers; /**< Laser rectangles, including scheduled infinite warnings and fades. */
    th15_item_array items; /**< Active items from th15_read_snapshot_with_items(); otherwise empty. */
} th15_snapshot;

/** @brief Open the first verified window. On failure *out is null. */
th15_result th15_open(th15_session **out);
/** @brief Release input and destroy once; null accepted. */
void th15_close(th15_session *session);
/** @brief Reserve foreground keyboard input. Does not change focus. */
th15_result th15_start(th15_session *session);
/** @brief Opt into background keyboard polling on the calling thread. Does not move focus.
 * @note May temporarily switch the verified process from DirectInput to its native
 * Win32 polling path. Stop or close on the same thread to restore it.
 */
th15_result th15_start_background(th15_session *session);
/** @brief Send scan codes to the desktop only while the game is foreground.
 * @note Focus changes can race SendInput. Zero releases owned keys even after focus loss.
 */
th15_result th15_set_input(th15_session *session, unsigned mask);
/** @brief Release keys and input reservation. Retry on failure before close. */
th15_result th15_stop(th15_session *session);
/** @brief Read scene state without attaching input. */
th15_result th15_read_status(const th15_session *session, th15_status *out);
/** @brief Initialize fresh snapshot storage before first use. */
void th15_snapshot_init(th15_snapshot *snapshot);
/** @brief Invalidate observations while retaining array capacities. */
void th15_snapshot_clear(th15_snapshot *snapshot);
/** @brief Release all arrays. Safe to repeat on initialized storage. */
void th15_snapshot_destroy(th15_snapshot *snapshot);
/** @brief Replace an initialized snapshot. Failure leaves it empty and reusable.
 * @note Reads are not atomic. Compare status before and after for a stable frame.
 */
th15_result th15_read_snapshot(const th15_session *session, th15_snapshot *out);
/** @brief Like th15_read_snapshot, with a full item-pool scan for diagnostics. */
th15_result th15_read_snapshot_with_items(const th15_session *session, th15_snapshot *out);

#ifdef __cplusplus
}
#endif
#endif
