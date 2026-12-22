"""Per-architecture choice between twin derived variants (2026-12-21 dev-sched-allops-fix-20261221).

Rule: a derived block variant is named <...>u<U><e><split...> where e = 'a' (exp2 numeric hvx_f16) or 'n' (exp2 numeric hvx_f16_neg_fixed;
derived only when the argument is proven <= 0, so both twins compute 2^x on the same domain).  The twins have the same loops, loads, stores and
registers; they differ only in the exp2 instruction sequence, whose length per architecture is the device fact device_hexagon.EXP2_OPS.
A pick made for one architecture (by a phone price or a model rank there) is carried to another architecture by swapping to the twin whose
exp2 sequence is shorter THERE, when that twin exists in the same candidate set (host-checked / S3 survivor).  Nothing else changes.
Applicability: names with an exp letter (blocks with exp2); otherwise the pick is returned unchanged.  Fallback: twin absent -> unchanged.
No operator names, shapes or inputs are looked at."""
import re
import device_hexagon as D

_NAME = re.compile(r"^(.*u\d+)([an])(.*)$")


def twin(name):
    m = _NAME.match(name)
    return None if not m else m[1] + ("n" if m[2] == "a" else "a") + m[3]


def exp_kind(name):
    m = _NAME.match(name)
    return None if not m else {"a": "any", "n": "neg"}[m[2]]


def retarget(pick, candidates, arch):
    """pick for `arch`: the pick itself, or its exp twin when the twin is a candidate and its exp2 sequence is shorter on arch"""
    k, t = exp_kind(pick), twin(pick)
    if k is None or t not in set(candidates):
        return pick
    ops = D.EXP2_OPS[arch]
    return t if ops[exp_kind(t)] < ops[k] else pick


# ---- register-operand twin (2026-12-22 dev-gdn-p4-20261222) ----
# Rule: the variants 'l' (R20: a per-row operand from a vector register lane) and 'h' (R36: a row operand that is the same for every row
# loaded once before the row loop) differ from their base variant only in where that operand comes from; values and order are the same.
# Device fact device_hexagon.REGISTER_ROW_OPERAND: the scalar VTCM read per row (and the aliasing reload) costs time, the register form not.
# So a pick is replaced by its twin with the most of these letters among the candidates (host-passed).  Applicability: a twin exists in
# the candidate set; fallback: the pick unchanged.  No operator names, shapes or inputs are looked at.
REG_LETTERS = ("lh", "l", "h")


def register_twins(pick, candidates):
    """names of candidates that are `pick` with register letters inserted at one place (most letters first)"""
    cand, out = set(candidates), []
    for add in REG_LETTERS:
        for i in range(1, len(pick) + 1):
            t = pick[:i] + add + pick[i:]
            if t in cand and t not in out:
                out.append(t)
    return out


def lowering_disable(picks, arch):
    """HexTile lowering rules to switch off when generating a kernel with these derived picks for `arch` (2026-12-22 dev-exp2-derive-v79).
    Rule: a pick with the fixed-point exp2 ('n') on an architecture whose toolchain miscompiles qf32 lane-sum states next to it
    (device_hexagon.QF32_LANE_SUM_WITH_FIXED_EXP2 False) -> ["lane_sum"] (IEEE lane sums, the existing generic opt-out of the lowering).
    Narrowed 2026-12-22 (dev-fa-gap-v79): fact "checked" -> lane_sum stays on only when every 'n' pick has a passed toolchain check
    (device_hexagon.QF32_LANE_SUM_CHECKED["<problem>:<variant>"] True); a pick without a record, or with a failed one, switches it off.
    picks: {problem: variant} (checked by problem and variant) or a list of variants (then a variant counts as passed only if every record of
    that variant name, of any problem, passed).  Applicability: picks with an exp letter; otherwise [].  No operator names, shapes or inputs are looked at."""
    f = D.QF32_LANE_SUM_WITH_FIXED_EXP2.get(arch, True)
    if f is True:
        return []
    items = list(picks.items()) if isinstance(picks, dict) else [(None, p) for p in picks]
    neg = [(k, p) for k, p in items if exp_kind(p) == "neg"]
    if not neg:
        return []
    if f is False:
        return ["lane_sum"]
    assert f == "checked", f
    rec = D.QF32_LANE_SUM_CHECKED.get(arch, {})

    def passed(k, p):
        if k is not None:
            return rec.get(f"{k}:{p}") is True
        r = [v for n, v in rec.items() if n.split(":", 1)[1] == p]
        return bool(r) and all(v is True for v in r)
    return [] if all(passed(k, p) for k, p in neg) else ["lane_sum"]


def priced_pick(problem, pick, candidates, arch):
    """pick for `arch` by the phone prices of that architecture (2026-12-22 dev-fa-gap-v79): device_hexagon.BLOCK_PRICE[arch][problem].
    Rule: among the candidates (host-passed) that have a price on `arch` measured under the lowering the rules give them now
    (lowering_disable: lane_sum on or off), take the cheapest.  Applicability: a price table for (arch, problem) with at least one usable
    candidate; fallback: the pick unchanged (e.g. the cross-architecture retarget).  No operator names, shapes or inputs are looked at
    beyond the problem key of the price table."""
    tab = D.BLOCK_PRICE.get(arch, {}).get(problem, {})
    ok = [(r["us"], v) for v, r in tab.items() if v in set(candidates) and r.get("lane_sum", True) == ("lane_sum" not in lowering_disable({problem: v}, arch))]
    return min(ok)[1] if ok else pick


def register_twin(pick, candidates):
    if not D.REGISTER_ROW_OPERAND:
        return pick
    t = register_twins(pick, candidates)
    return t[0] if t else pick
