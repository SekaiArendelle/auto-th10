#ifndef AUTO_TH_SNAPSHOT_ARRAY_H
#define AUTO_TH_SNAPSHOT_ARRAY_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* Backends own their typed arrays and failure results. Report the same
 * capacity that growth attempted, saturating an unrepresentable request. */
static size_t snapshot_next_capacity(size_t capacity) {
    return capacity == 0 ? 16u : (capacity > SIZE_MAX / 2u ? SIZE_MAX : capacity * 2u);
}

static void *snapshot_grow_array(void *data, size_t capacity, size_t element_size, size_t *new_capacity) {
    const size_t capacity_candidate = snapshot_next_capacity(capacity);
    void *new_data;

    if (element_size == 0 || capacity_candidate == SIZE_MAX || capacity_candidate > SIZE_MAX / element_size) {
        return NULL;
    }
    new_data = realloc(data, capacity_candidate * element_size);
    if (new_data != NULL) {
        *new_capacity = capacity_candidate;
    }
    return new_data;
}

#define TH_DEFINE_APPEND(name, array_type, value_type) \
    static bool name(array_type *array, value_type value) { \
        if (array->size == array->capacity) { \
            size_t new_capacity = 0; \
            void *new_data = snapshot_grow_array(array->data, array->capacity, sizeof(*array->data), &new_capacity); \
            if (new_data == NULL) { \
                return false; \
            } \
            array->data = (value_type *)new_data; \
            array->capacity = new_capacity; \
        } \
        array->data[array->size++] = value; \
        return true; \
    }

#endif
