"""The premise cs <= m of FA decode (le= of fad_exp) and the rules of tw_kernel/steps/premises.py.
  proof     premises.proven derives every le= of an example that a queue kernel uses from its serial program; a changed program or formula loses the proof, and
            queue_generate.py refuses it
  numbers   the scores, the parts and the running maximum in FP16 as the kernel rounds them (-inf is -65504 there, and true -inf too), many inputs with masks of -inf, -65504,
            whole blocks and rows without a column, large scores: cs <= m at every place
usage: python -B tests/test_premises.py          exit 0 when everything passes"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ring_kernel import ROOT, example  # noqa: E402
import premises  # noqa: E402
import queue_generate as G  # noqa: E402

LOG2E = np.float16(1.4426950408889634)


def places(q, k, mask, block, parts, low):
    """(places, places with cs > m, places with cs = -inf or lowest) of one K/V head: q [G, D], k [KV, D], mask [KV]"""
    f16 = lambda x: np.asarray(x, np.float32).astype(np.float16)
    m, n, bad, out = np.full(len(q), np.float32(-10000)), 0, 0, 0
    with np.errstate(all="ignore"):
        for a in range(0, len(k), block):
            sc = f16((q.astype(np.float32) @ k[a:a + block].astype(np.float32).T) * np.float32(1.4426950408889634 / np.sqrt(128)))
            mk = mask[a:a + block]
            cs = np.where(mk > -16, f16(sc.astype(np.float32) + f16(mk.astype(np.float32) * LOG2E)), np.float16(low)).astype(np.float16)
            step = -(-cs.shape[1] // parts) if parts > 1 else cs.shape[1]
            pm = np.stack([cs[:, b:b + step].max(1) for b in range(0, cs.shape[1], step)])
            row = np.maximum(pm.max(0), m.astype(np.float16))
            m = np.maximum(m, pm.max(0).astype(np.float32))
            n, bad, out = n + cs.size, bad + int((~(cs <= row[:, None])).sum()), out + int((cs <= -65504).sum())
    return n, bad, out


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:72s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)
    fa = example("fa_decode")
    report("proof: fad_exp cs <= m", premises.proven(fa).get("fad_exp") == {("cs", "m")}, str(premises.proven(fa).get("fad_exp")))
    edits = [("the maximum of the parts is not in mrow", "mrow = max(rm, f16(m)) ", "mrow = f16(m) "), ("mrow is a sum", "mrow = max(rm, f16(m)) ", "mrow = rm + f16(m) "),
             ("pm is the maximum of other numbers", "pm = max_j(s) ", "pm = max_j(scores) "), ("pm is a sum", "pm = max_j(s) ", "pm = sum_j(s) "),
             ("cs is not what pm is the maximum of", "cs = s  ", "cs = s + 1  "), ("the parts are added", "rm   = max_i(pm)", "rm   = sum_i(pm)"),
             ("exp takes the maximum of the items before", "fad_exp(cs, mrow)", "fad_exp(cs, maxima)", "p, ps = fad_exp(cs, maxima)\n            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)"),
             ("exp takes another row", "cs: Row[f16], m: Vec[f16]", "cs: Row[f16].T, m: Vec[f16]")]
    with tempfile.TemporaryDirectory() as tmp:
        for what, a, b, *swap in edits:
            t = fa.read_text()
            if swap:
                a, b = "            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)\n            p, ps = fad_exp(cs, mrow)", "            " + swap[0]
            assert t.count(a) == 1, a
            q = example("fa_decode", t.replace(a, b), tmp)
            left = premises.proven(q).get("fad_exp", set())
            try:
                G.build(q, dict(depth=2, lead=2, store="sync", BC=64, order=[[0, 0], [8, -1], [1, 1], [2, 1], [3, 0], [9, -1]]), dict(KV=300, H=12, KVH=3), "v79")
                got = "accepted"
            except (Exception, SystemExit) as x:                        # any refusal
                got = "refused: " + str(x).split(".py:", 1)[-1][:90]
            report(f"no proof: {what}", not left and got != "accepted", got)
    # a block taken alone: what its file declares is proven as well, a file without a program keeps its declaration
    import problems
    with tempfile.TemporaryDirectory() as tmp:
        for what, le, want in (("the proven one", '[("cs", "m")]', True), ("the other way round", '[("m", "cs")]', False), ("one true, one not", '[("cs", "m"), ("m", "cs")]', False)):
            q = example("fa_decode", fa.read_text().replace("@block\ndef fad_exp", f"@block(le={le})\ndef fad_exp"), tmp)
            try:
                p = problems.lang.translate(problems.blocks_of(q)["fad_exp"])
                got = p.get("order") == (("cs", "m"),)
                note = str(p.get("order"))
            except problems.lang.BlockError as x:
                got, note = False, str(x).split(": ", 1)[-1][:90]
            report(f"declared in the file: {what}", got == want, note)
    r, total, wrong, low_ = np.random.default_rng(5), 0, 0, 0
    for t in range(400):
        KV, H = int(r.integers(1, 700)), int(r.integers(1, 9))
        q, k = (r.standard_normal((n, 128)) * 10 ** r.uniform(-1, 1.6) for n in (H, KV))
        mask = np.where(r.random(KV) < r.choice([0, .15, .6, 1]), r.choice([-np.inf, -65504., -16., -15.9]), r.choice([0., -.1]))
        if t % 3 == 0:
            mask[64:128] = -np.inf
        n, b, o = places(q.astype(np.float16), k.astype(np.float16), mask.astype(np.float16), int(r.choice([64, 128, 512])), int(r.integers(1, 7)), [-65504, -np.inf][t % 2])
        total, wrong, low_ = total + n, wrong + b, low_ + o
    report("numbers: cs <= m at every place", wrong == 0 and total > 10 ** 5 and low_ > 10 ** 4, f"{total} places, {wrong} above, {low_} at or below -65504")
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
