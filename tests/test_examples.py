"""The tables read from examples/*.py against the golden copies of the tables of the earlier data-table layout (tests/golden, made from
commit aca20f5: tw_gen/problems.py P, tw_llm/steps/gdn_serial*.py, lag_programs/, ring_programs/, token_programs/, tw_llm/*_serial.py).

  problems   tw_gen/problems.P (built from the @block equations of examples/*.py) == the 58 hand-written problem dicts, item by item.  The
             equation text is compared without a trailing newline (the hand-written softmax / softmax_nomask ended with one); the order of the
             top-level keys of a problem dict is not compared (the order of its tensors and of its state is)
  serial     every upper-case data constant of every serial program (serial_front.load: tables of the serial program + its cost model) ==
             the golden one; added names: VARIANTS, ITEM_PARAMS, SERIAL.  Cost-model functions evaluated on every shape (core plan; the plan
             list of a lag program by its sha256)
  skeletons  tw_llm/common.parse of the FA / GEMM prefill programs == the golden parse (block descriptions, translated to English, left out)
usage: python -B tests/test_examples.py          exit 0 when everything is equal"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "tests/golden"
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tw_gen"), str(ROOT / "tw_llm"), str(ROOT / "tw_llm/steps")]
import canon as C  # noqa: E402
import common  # noqa: E402
import serial_front as F  # noqa: E402
from problems import P  # noqa: E402

EX = ROOT / "examples"
ADDED = {"VARIANTS", "ITEM_PARAMS", "SERIAL"}
PROGRAMS = {"gdn_serial": ("gdn_prefill.py", "step"), "gdn_serial_d3": ("gdn_prefill.py:d3", "step"),
            "lag_kda": ("kda_prefill.py", "lag"), "lag_mamba2": ("mamba2_prefill.py", "lag"),
            "ring_fa_decode": ("fa_decode.py", "ring"), "ring_gdn_decode": ("gdn_decode.py", "ring"), "ring_gemm_decode": ("gemm_decode.py", "ring"),
            "tok_dsa_indexer": ("dsa_indexer.py", "tokens")}
SKELETONS = {"skel_fa_serial": "fa_prefill.py", "skel_fa_nomask_serial": "fa_prefill_nomask.py", "skel_fa_range_serial": "fa_prefill_range.py",
             "skel_gemm_serial": "gemm_prefill_packed.py"}


def j(x):
    return json.loads(json.dumps(x))


def evaluated(kind, m):
    if kind == "lag":
        return [dict(shape=C.canon(s), core=C.canon(m.CORE(s)), P=m.P(s, m.CORE(s)), onchip=m.ONCHIP(s, m.CORE(s)), tag=m.TAG(s),
                     plans_sha256=hashlib.sha256(json.dumps(C.canon(list(m.PLANS(s))), sort_keys=True).encode()).hexdigest()) for s in m.SHAPES]
    if kind == "ring":
        return C.evaluated(vars(m), m.SHAPES, ("ITEMS", "STREAMS", "FETCH_KIB", "STORE_KIB", "COMPUTE_US", "FIXED_US", "ONCHIP"), m.CORE)
    if kind == "step":
        return None
    if kind == "tokens":
        return [dict(shape=C.canon(s), r=C.canon(m.RINGS(s)), mu=m.MATRIX_US(s), pu=m.PACK_US(s), fu=m.FINISH_US(s), ku=m.KPACK_US(s), fx=m.FIXED_US(s))
                for s in m.SHAPES]


def main():
    bad = []
    gp = {k: [[f, x.rstrip("\n") if f == "eqs" else x] for f, x in v] for k, v in json.load(open(G / "problems.json")).items()}
    np_ = j({k: C.problem(dict(v, eqs=v["eqs"].rstrip("\n"))) for k, v in P.items()})
    for k in sorted(set(gp) | set(np_)):
        if gp.get(k) != np_.get(k):
            bad.append(f"problem {k}")
    print(f"problems: {len(np_)} built, {len(gp)} golden, {sum(gp.get(k) == np_.get(k) for k in gp)} equal")
    gs = json.load(open(G / "serial.json"))
    for key, (spec, kind) in PROGRAMS.items():
        m = F.load(EX / spec if ":" not in spec else f"{EX}/{spec}", kind)
        new = j(C.constants(vars(m)))
        gold = {a: b for a, b in gs[key].items() if a != "_eval"}
        diff = sorted(a for a in set(gold) | set(new) - ADDED if new.get(a) != gold.get(a))
        ev = j(evaluated(kind, m))
        if gs[key].get("_eval") != ev:
            diff.append("<evaluated cost model>")
        print(f"{key:18s} examples/{spec:22s} {'equal' if not diff else 'DIFF ' + str(diff)}")
        bad += [f"{key} {d}" for d in diff]
    for key, f in SKELETONS.items():
        sk = common.parse(EX / f)
        for b in sk.blocks.values():
            b.prompt = None
        ok = j(C.canon(sk)) == gs[key]
        print(f"{key:18s} examples/{f:22s} {'equal' if ok else 'DIFF'}")
        bad += [] if ok else [key]
    for f in ("gemm_prefill.py",):
        common.parse(EX / f)
    F.parse(EX / "gemm_pack_weight.py")
    print("input-only programs parse: gemm_prefill.py, gemm_pack_weight.py")
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
