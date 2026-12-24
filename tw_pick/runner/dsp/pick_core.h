/* The table of the programs in one DSP library (written by tw_pick/phone.py) and the hook that tells where a program puts its buffers. */
#pragma once
#include "self/buffer.h"
#include "self/runtime.h"
#include <stdint.h>
typedef self_status (*pick_fn)(self_buffer, int32_t, int32_t, self_runtime *, void *, size_t, void *, size_t);
typedef struct { const char *id; pick_fn fn; } pick_entry;
extern const pick_entry pick_table[];
extern const unsigned pick_count;
self_status pick_alloc(void *base, size_t capacity, size_t *next, size_t bytes, self_dtype type, size_t alignment, self_buffer *out);
