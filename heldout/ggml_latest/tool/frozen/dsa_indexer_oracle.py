#!/usr/bin/env python3
"""FP64 oracle + deterministic inputs for the DSA lightning indexer (feasibility gate 2026-12-07).

Operator boundary = GGML_OP_LIGHTNING_INDEXER (llama.cpp 5aeac37a3):
  ggml/include/ggml.h:2668-2684, ggml/src/ggml.c:6445-6477 (shape asserts, F32 result),
  ggml/src/ggml-cpu/ops.cpp:12432-12510 (reference loop):

      res[s][t][ik] = sum_h max(dot(q[s][t][h][:], k[s][ik][:]), 0) * w[s][t][h]  +  mask[s % nm][t][ik]

  ggml layouts (ne order, first index fastest):
      q    [D, H, T, ns]  f32      -> C order q[ns][T][H][D]
      k    [D, 1, S, ns]  any type -> k[ns][S][D]   (KV-cache indexer keys; converted to f32 per row)
      w    [H, T, 1, ns]  f32      -> w[ns][T][H]   PRESCALED by 1/sqrt(D*H) outside the op
                                      (src/models/deepseek32.cpp:269)
      mask [S, T, 1, nm]  f16      -> mask[nm][T][S]  additive, 0 / -inf (causal + cache validity)
      res  [S, T, 1, ns]  f32      -> res[ns][T][S]
  Nothing else is inside the op: RoPE, the Hadamard rotation, LayerNorm of k and top-k are outside.

This gate uses one stream (ns = nm = 1) and fp16 q / k / w / mask (project default "FP16 only";
DeepSeek-V3.2 itself runs the indexer in fp8, ggml CPU in f32 with any-typed K).  The oracle is
evaluated in float64 on the fp16-rounded inputs.

Inputs (synthetic, seed 1234; magnitudes follow the graph around the op):
  k : LayerNorm output rotated by an orthonormal Hadamard  -> N(0,1) per element
  q : low-rank projection of an RMS-normed vector, rotated -> N(0,1) per element
  w : (indexer_proj @ cur) / sqrt(D*H)                     -> N(0,1) / sqrt(D*H)
  mask[t][s] = 0 if s <= S - T + t else -inf   (prefill of the last T positions of an S-long cache)

Usage: dsa_indexer_oracle.py OUT_DIR T S H D     (writes q.raw qT.raw k.raw kT.raw w.raw mask.raw fp16,
                                                  ref_fp64.npy, meta.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

SEED = 1234


def make_inputs(T, S, H, D, seed=SEED):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((T, H, D)).astype(np.float16)
    k = rng.standard_normal((S, D)).astype(np.float16)
    w = (rng.standard_normal((T, H)) / np.sqrt(D * H)).astype(np.float16)
    s = np.arange(S)[None, :]
    t = np.arange(T)[:, None]
    mask = np.where(s <= S - T + t, 0.0, -np.inf).astype(np.float16)
    return dict(q=q, k=k, w=w, mask=mask)


def oracle(q, k, w, mask, chunk=32):
    """float64 reference, res[T][S]."""
    q = q.astype(np.float64); k = k.astype(np.float64); w = w.astype(np.float64)
    T = q.shape[0]
    out = np.empty((T, k.shape[0]), np.float64)
    for t0 in range(0, T, chunk):
        qk = q[t0:t0 + chunk] @ k.T                      # [c][H][S]
        out[t0:t0 + chunk] = np.einsum('ths,th->ts', np.maximum(qk, 0.0), w[t0:t0 + chunk])
    return out + mask.astype(np.float64)


def oracle_loop(q, k, w, mask, t, s):
    """Literal transcription of ops.cpp:12493-12509 for one (t, s) (self-check of `oracle`)."""
    score = 0.0
    for h in range(q.shape[1]):
        qk = float(np.dot(q[t, h].astype(np.float64), k[s].astype(np.float64)))
        score += max(qk, 0.0) * float(w[t, h])
    return score + float(mask[t, s])


def main():
    out = Path(sys.argv[1]); T, S, H, D = map(int, sys.argv[2:6])
    out.mkdir(parents=True, exist_ok=True)
    a = make_inputs(T, S, H, D)
    ref = oracle(**a)
    rng = np.random.default_rng(7)
    for _ in range(200):
        t = int(rng.integers(T)); s = int(rng.integers(S))
        r = oracle_loop(a['q'], a['k'], a['w'], a['mask'], t, s)
        assert (np.isinf(r) and np.isinf(ref[t, s])) or abs(r - ref[t, s]) <= 1e-12 * max(1, abs(r)), (t, s, r, ref[t, s])
    for n, x in a.items():
        x.tofile(out / f'{n}.raw')
    np.ascontiguousarray(a['k'].T).tofile(out / 'kT.raw')
    np.ascontiguousarray(a['q'].transpose(0, 2, 1)).tofile(out / 'qT.raw')   # [T][D][H], QNN head-last variants
    np.save(out / 'ref_fp64.npy', ref)
    fin = np.isfinite(ref)
    qk = a['q'][:8].astype(np.float64) @ a['k'].astype(np.float64).T
    meta = dict(T=T, S=S, H=H, D=D, seed=SEED, dtype='float16', streams=1,
                mac=T * S * H * D, flop=2 * T * S * H * D, qk_elements=T * S * H,
                ref_absmax_unmasked=float(np.abs(ref[fin]).max()), ref_rms_unmasked=float(np.sqrt(np.mean(ref[fin] ** 2))),
                masked_fraction=float((~fin).mean()), qk_absmax_first8=float(np.abs(qk).max()), qk_std_first8=float(qk.std()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
