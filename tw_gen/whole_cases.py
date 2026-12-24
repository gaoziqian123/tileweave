"""Inputs of the whole kernels, as the kernel functions take them, with the float64 answers: every kind of value the operator is checked on.

    kinds(example)                     the names of the kinds, the normal input first
    case(example, shape, kind)         ({tensor: input}, {tensor: answer}); names in small letters, without _ddr"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "ref"), str(HERE)]
import ops_ref as R  # noqa: E402


def _gdn():
    import gdn_stress
    return gdn_stress


def packed(w):
    """N x K weights -> tiles of the turned weights, 32 of the N rows at a time (examples/gemm_pack_weight.py)"""
    n, k = w.shape
    x = w.reshape(n // 32, 32, k).swapaxes(1, 2).reshape(n // 32, k // 32, 16, 2, 32).swapaxes(3, 4)
    return x.reshape(n, k)


KDA = {f"{g}_{s}" + ("" if x == 1 else f"_x{x}"): (g, s, x) for g, s in (("kimi", "random"), ("weak", "random"), ("stress", "random"), ("kimi", "zero")) for x in (1, 8)}


def kinds(example):
    if example.startswith("fa_prefill"):
        return (*R.every_kind("fa_prefill"),)
    return dict(kda_prefill=tuple(KDA), mamba2_prefill=("real", "real_x8", "dt_big"), dsa_indexer=("synth", "masked_rows", "all_negative", "mask_finite", "w_tiny", "q_x16"),
                gdn_prefill=(*R.KINDS["gdn_prefill"], *_gdn().KINDS)).get(example) or R.every_kind(example.removesuffix("_packed"))


def case(example, shape, kind):
    low = lambda d, **as_: {as_.get(k, k).lower(): np.asarray(v) for k, v in d.items()}
    f64 = lambda d: {k: np.asarray(v, np.float64) for k, v in d.items()}
    if example == "gdn_prefill":
        T, = shape.values()
        a = _gdn().inputs(T, kind) if kind in _gdn().KINDS else R.gdn_prefill_inputs(dict(T=T, HK=16, HV=32), kind)
        return low(a), low(_gdn().oracle(f64(a)))
    if example == "kda_prefill":
        import kda_inputs as I
        import kda_oracle as O
        g, s0, x = KDA[kind]
        a = I.make_inputs(shape["T"], shape["n_heads"], gate=g, s0=s0)[0]
        a.update(v=a["v"] * x, S0=a["S0"] * x)
        b = f64(a)
        return low(a), low({k: O.kda_oracle(b["q"], b["k"], b["v"], b["g"], b["beta"], b["S0"])[k] for k in ("O", "S1")})
    if example == "mamba2_prefill":
        import mamba2_inputs as I
        import mamba2_oracle as O
        a = I.make_inputs(shape["T"], shape["n_heads"], shape["n_groups"], variant=kind.split("_x")[0])[0]
        if kind.endswith("_x8"):
            a.update(x=a["x"] * 8, S0=a["S0"] * 8)
        b = f64(a)
        r = O.mamba2_oracle(b["x"], b["dt"], b["A"], b["B"], b["C"], b["S0"], b["dt_bias"])
        return low(a, A="a_diag", B="bm", C="cm"), dict(y=r["O"], s1=r["S1"])
    if example == "dsa_indexer":
        import dsa_indexer_inputs as I
        import dsa_indexer_oracle as O
        a = I.make_variant(kind, shape["T"], shape["S"], shape["n_heads"], shape["D"])
        return low(a), dict(res=O.oracle(**a))
    if example == "gdn_decode":
        a = R.inputs_of("gdn_decode", shape, kind)
        return low(a, gates="g", betas="beta"), low(R.gdn_decode_oracle(f64(a)), output="o")
    if example.startswith("fa_"):
        op = "fa_decode" if example == "fa_decode" else "fa_prefill"
        a = R.inputs_of(op, shape, kind)
        return low(a), low(R.fa_oracle(a))
    op = example.removesuffix("_packed")
    a = R.inputs_of(op, shape, kind)
    y = a["X"].astype(np.float64) @ a["W"].astype(np.float64).T
    return (dict(x=a["X"], wp=packed(a["W"])) if example.endswith("_packed") else dict(x=a["X"], w=a["W"])), dict(y=y)
