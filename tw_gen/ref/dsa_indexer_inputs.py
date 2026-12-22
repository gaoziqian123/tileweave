#!/usr/bin/env python3
"""Input variants for the DSA lightning indexer ref stage (2026-12-07), on top of the gate's
synthetic generator (dsa_indexer_oracle.make_inputs, seed 1234; unchanged).

Every variant returns fp16 arrays q [T][H][D], k [S][D], w [T][H], mask [T][S].
Category `gate` = must meet atol 0.002 / rtol 0.02 against the FP64 oracle;
`known_limit` = reported only (fp16 HMX operands overflow by construction).

  synth        gate   the gate's inputs: q, k ~ N(0,1), w ~ N(0,1)/sqrt(D*H), causal-style mask
  all_negative gate   q = -|q|, k = |k|: every dot product is negative, res = mask exactly
  masked_rows  gate   synth with every 5th row and the last 3 rows fully masked (-inf)
  mask_finite  gate   synth with a finite additive mask (values in {0, -1.5, 2.25, -inf})
  w_tiny       gate   w * 2^-9: most weights are fp16 subnormals
  q_x16        known_limit   q * 16: |q.k| up to about 1e3, in range, but the fp16 rounding of the
                             HMX products (ulp 0.5 at 1e3) times |w| can exceed the fixed atol 0.002
                             on a few elements; the RMS-relative error is unchanged (scale-invariant)
  q_x4096      known_limit   q * 4096: q.k exceeds the fp16 range (65504) for most elements
"""
import numpy as np

from dsa_indexer_oracle import SEED, make_inputs, oracle  # noqa: F401  (re-exported)

VARIANTS = {
    "synth": "gate", "all_negative": "gate", "masked_rows": "gate", "mask_finite": "gate",
    "w_tiny": "gate", "q_x16": "known_limit", "q_x4096": "known_limit",
}


def make_variant(variant, T, S, H, D, seed=SEED):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    a = make_inputs(T, S, H, D, seed)
    q, k, w, mask = a["q"], a["k"], a["w"], a["mask"]
    if variant == "all_negative":
        q = -np.abs(q)
        k = np.abs(k)
    elif variant == "masked_rows":
        mask = mask.copy()
        mask[::5, :] = -np.inf
        mask[-3:, :] = -np.inf
    elif variant == "mask_finite":
        rng = np.random.default_rng(seed + 1)
        sel = rng.integers(0, 4, size=mask.shape)
        mask = np.choose(sel, [0.0, -1.5, 2.25, -np.inf]).astype(np.float16)
    elif variant == "w_tiny":
        w = (w.astype(np.float64) * 2.0 ** -9).astype(np.float16)
    elif variant == "q_x16":
        q = (q.astype(np.float32) * 16).astype(np.float16)
    elif variant == "q_x4096":
        q = (q.astype(np.float32) * 4096).astype(np.float16)
    out = dict(q=np.ascontiguousarray(q, np.float16), k=np.ascontiguousarray(k, np.float16),
               w=np.ascontiguousarray(w, np.float16), mask=np.ascontiguousarray(mask, np.float16))
    assert out["q"].shape == (T, H, D) and out["k"].shape == (S, D) and out["w"].shape == (T, H) and out["mask"].shape == (T, S)
    return out


def compare(res, ref, atol=0.002, rtol=0.02):
    """res f32 [T][S] vs FP64 oracle.  Masked (oracle == -inf) elements must be exactly -inf;
    every other element must be finite and within atol + rtol*|ref|."""
    res = np.asarray(res)
    ref = np.asarray(ref, np.float64)
    masked = np.isneginf(ref)
    if not np.all(np.isfinite(ref) | masked):
        raise ValueError("oracle has NaN/+inf")
    r64 = res.astype(np.float64)
    masked_bad = int(np.count_nonzero(masked & ~np.isneginf(r64)))
    un = ~masked
    nonfinite = int(np.count_nonzero(un & ~np.isfinite(r64)))
    fin = un & np.isfinite(r64)
    err = np.abs(r64[fin] - ref[fin])
    tol = atol + rtol * np.abs(ref[fin])
    viol = int(np.count_nonzero(err > tol))
    den = float(np.sum(ref[fin] ** 2))
    out = dict(
        elements=int(ref.size), masked=int(masked.sum()), masked_not_neg_inf=masked_bad,
        unmasked_nonfinite=nonfinite, nan=int(np.isnan(r64).sum()), pos_inf=int(np.isposinf(r64).sum()),
        tolerance_violations=viol, atol=atol, rtol=rtol,
        max_abs_err=float(err.max()) if err.size else 0.0,
        max_err_over_tol=float((err / tol).max()) if err.size else 0.0,
        rms_abs_err=float(np.sqrt(np.mean(err ** 2))) if err.size else 0.0,
        rms_rel_err=float(np.sqrt(np.sum(err ** 2) / den)) if den > 0 else 0.0,
        ref_rms=float(np.sqrt(den / max(1, int(fin.sum())))), ref_absmax=float(np.abs(ref[fin]).max()) if err.size else 0.0,
    )
    out["pass"] = masked_bad == 0 and nonfinite == 0 and viol == 0
    return out
