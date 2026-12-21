#pragma once
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *data;
    self_dtype datatype;
    size_t bytes;
} self_buffer;

// Carve one aligned buffer from caller-provided memory. next_offset is a byte
// counter owned by the caller; no layouts, views, phases or kernel policy.
self_status self_buffer_alloc(void *base, size_t capacity, size_t *next_offset,
                              size_t bytes, self_dtype datatype, size_t alignment,
                              self_buffer *out);

#ifdef __cplusplus
}
#endif
