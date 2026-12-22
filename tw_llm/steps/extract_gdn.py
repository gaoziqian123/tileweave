"""Copy the phase bodies of kernel_m6 verbatim into blocks/gdn/<name>.py (labelled hand, with file:line) and the derived p3 pick (tw_gen, derive-fix
pick F_nRb4u1twl+nRb4u1t) into blocks/gdn/p3.py; writes blocks/gdn/sources.json.   usage: python3 extract_gdn.py"""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parents[2]
M6 = P / "tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py"
DERIVED = P / "hexagon-build/results/dev-derive-fix-20261220/after/sources.json"
OUT = HERE / "blocks/gdn"
# block name -> functions of kernel_m6 that make it up (in file order); "preamble" = module constants, layouts and helpers
PARTS = {"preamble": None, "p_state_pack": ["p_state_half", "p_state_pack"], "p1a": ["p1a"], "p1b": ["p1b"], "p2": ["p2"], "p4": ["p4"], "p5": ["p5"],
         "p6": ["p6"], "hmx_kk": ["hmx_kk"], "hmx_h1": ["hmx_h1"], "hmx_h2": ["hmx_h2"], "hmx_h3": ["hmx_h3"], "fetch_gb": ["fetch_gb"], "fetch_qkv": ["fetch_qkv"],
         "fetch_state": ["fetch_state"]}


def spans(lines):
    """function name -> (first line incl. decorator, last line), 1-based, trailing blank lines dropped"""
    starts = [i for i, x in enumerate(lines) if x.startswith("def ")]
    out = {}
    for k, i in enumerate(starts):
        a = i - 1 if lines[i - 1].startswith("@") else i
        z = (starts[k + 1] - 1 if k + 1 < len(starts) else len(lines)) - 1
        z -= lines[starts[k + 1] - 1].startswith("@") if k + 1 < len(starts) else 0
        while not lines[z].strip() or lines[z].startswith("#") or re.match(r"[A-Z_]+ = ", lines[z]):
            z -= 1
        out[re.match(r"def (\w+)", lines[i])[1]] = (a + 1, z + 1)
    return out


def main():
    lines = M6.read_text().split("\n")
    sp, src = spans(lines), {}
    OUT.mkdir(parents=True, exist_ok=True)
    for b, fns in PARTS.items():
        if fns is None:
            a, z = 8, sp["prefix"][1]                      # GROUP .. the last helper
        else:
            a, z = sp[fns[0]][0], sp[fns[-1]][1]
        text = "\n".join(lines[a - 1:z]) + "\n"
        (OUT / f"{b}.py").write_text(text)
        src[b] = dict(origin="hand", file=str(M6.relative_to(P)), lines=f"{a}-{z}", sha256=hashlib.sha256(text.encode()).hexdigest())
    d = json.loads(DERIVED.read_text())["gdn_p3_fused"]["nRb4u1twl+nRb4u1t"]
    assert hashlib.sha256(d.encode()).hexdigest().startswith("753ccffb")
    a, z = sp["p3"]
    wrap = ("\n\n@H.inline\ndef p3(tid, b, g, bf):\n    \"\"\"derived (tileweave/tw_gen pick F_nRb4u1twl+nRb4u1t, dev-derive-fix-20261220): v' = beta (v - k S), a = qk * decay_a\"\"\"\n"
            "    gdn_p3_w1(0, 1, b.vr[g, bf, tid], b.vi[g, tid], b.beta[g, tid], b.vp[g, tid], 64, b.qk[g, tid], b.decay_a[g, tid], b.a[g, tid])\n")
    text = d.rstrip("\n") + "\n" + wrap
    (OUT / "p3.py").write_text(text)
    src["p3"] = dict(origin="derived", file=str(DERIVED.relative_to(P)), key="gdn_p3_fused/nRb4u1twl+nRb4u1t", sha256_pick=hashlib.sha256(d.encode()).hexdigest(),
                     wrapper="same call as dev-block-derive3-20261220/kernel/B/T960/kernel.py p3", replaces=f"{M6.relative_to(P)}:{a}-{z}", sha256=hashlib.sha256(text.encode()).hexdigest())
    (OUT / "sources.json").write_text(json.dumps(src, indent=1) + "\n")
    for b, x in src.items():
        print(b, x.get("lines") or x["key"])


if __name__ == "__main__":
    main()
