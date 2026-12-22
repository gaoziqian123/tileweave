#pragma once
/* Wire contract of the held-out differential-attention prefill probe (runner, skel).  Plain C.
 *   out[h] = softmax(Q1 K1^T s + mask) V - lam * softmax(Q2 K2^T s + mask) V, s = 1/sqrt(128)
 * Slab: Q1 Q2 K1 K2 [H][T][128] fp16 | V [H][T][256] fp16 | mask [T][T] fp16 | out [H][T][256] fp32,
 * every region starts at a multiple of 256 bytes.  T and H are fixed per artifact (DIFF_TOKENS / DIFF_HEADS). */
#include <stddef.h>
#include <stdint.h>

#define DIFF_D 128u
#define DIFF_DV 256u
#define DIFF_ALIGN 256u

enum diff_status { DIFF_OK = 0, DIFF_ERR_ARGUMENT = 1, DIFF_ERR_SLAB_TOO_SMALL = 4, DIFF_ERR_PLATFORM = 7 };

typedef struct { size_t q1, q2, k1, k2, v, mask, out, bytes; } diff_slab_offsets;

static inline size_t diff_up(size_t x) { return (x + DIFF_ALIGN - 1u) / DIFF_ALIGN * DIFF_ALIGN; }

static inline int diff_slab_build(uint32_t tokens, uint32_t heads, diff_slab_offsets *s) {
    if (!tokens || tokens > 1024u || !heads || heads > 64u || !s) return DIFF_ERR_ARGUMENT;
    const size_t qk = (size_t)heads * tokens * DIFF_D * 2u, vb = (size_t)heads * tokens * DIFF_DV * 2u;
    s->q1 = 0;
    s->q2 = diff_up(s->q1 + qk);
    s->k1 = diff_up(s->q2 + qk);
    s->k2 = diff_up(s->k1 + qk);
    s->v = diff_up(s->k2 + qk);
    s->mask = diff_up(s->v + vb);
    s->out = diff_up(s->mask + (size_t)tokens * tokens * 2u);
    s->bytes = s->out + (size_t)heads * tokens * DIFF_DV * 4u;
    return DIFF_OK;
}
