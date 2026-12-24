"""The tables read from examples/*.py against the golden copies of the tables of the earlier data-table layout (tests/golden, made from
commit aca20f5: tw_gen/problems.py P, tw_llm/steps/gdn_serial*.py, lag_programs/, ring_programs/, token_programs/, tw_llm/*_serial.py).

  problems   tw_gen/problems.P (built from the @block equations of examples/*.py) == the golden problem dicts, item by item (58 hand-written ones; the later
             ones, 2026-12-22, are recorded from the examples).  The
             equation text is compared without a trailing newline (the hand-written softmax ended with one); the order of the
             top-level keys of a problem dict is not compared (the order of its tensors and of its state is)
  serial     every upper-case data constant of every serial program (serial_front.load: tables of the serial program + its cost model) ==
             the golden one; added names: VARIANTS, ITEM_PARAMS, SERIAL.  Cost-model functions evaluated on every shape (core plan)
  skeletons  tw_kernel/common.parse of the FA / GEMM prefill programs == the golden parse (block descriptions, translated to English, left out)
  code       every vector block of the FA / GEMM prefill programs has derived code
  grain      a size that is not a multiple of what a block needs is reported
usage: python -B tests/test_examples.py          exit 0 when everything is equal"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "tests/golden"
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tw_gen"), str(ROOT / "tw_kernel"), str(ROOT / "tw_kernel/steps")]
import canon as C  # noqa: E402
import common  # noqa: E402
import serial_front as F  # noqa: E402
from problems import P  # noqa: E402

EX = ROOT / "examples"
ADDED = {"BUILD", "OFF", "SWEEP", "ITEM_PARAMS", "SERIAL"}
PROGRAMS = {"gdn_serial": ("gdn_prefill.py", "step"),
            "lag_kda": ("kda_prefill.py", "lag"), "lag_mamba2": ("mamba2_prefill.py", "lag"),
            "ring_fa_decode": ("fa_decode.py", "ring"), "ring_gdn_decode": ("gdn_decode.py", "ring"), "ring_gemm_decode": ("gemm_decode.py", "ring"),
            "lag_dsa": ("dsa_indexer.py", "lag")}
SKELETONS = {"skel_fa_range_serial": "fa_prefill_range.py",
             "skel_gemm_serial": "gemm_prefill_packed.py"}


def j(x):
    return json.loads(json.dumps(x))


def evaluated(kind, m):
    if kind == "lag":
        return [m.TAG(s) for s in m.SHAPES]
    if kind == "ring":
        return C.evaluated(vars(m), m.SHAPES, ("ITEMS", "STREAMS", "FETCH_KIB", "STORE_KIB", "COMPUTE_US", "FIXED_US", "ONCHIP"), m.CORE)
    if kind == "step":
        return None


def derived_code():
    """[vector block of the prefill examples that has no derived code]"""
    import derived
    bad = []
    for f in SKELETONS.values():
        have, defs = derived.code(EX / f), F.definitions(ast.parse((EX / f).read_text()))
        pair = common._literals(ROOT / "tw_kernel/steps/schedules" / f).get("FUSE", {})                    # one of the two is the vector block
        want = {b for b in common.parse(EX / f).blocks if any(defs[x][0] in ("vector", "main") for x in pair.get(b, [b]))}
        bad += [f"{f}: vector blocks {sorted(want)}, derived code for {sorted(have)}"] if set(have) != want else []
    return bad


def main():
    bad = derived_code()
    print(f"derived code: {'equal' if not bad else 'DIFF ' + str(bad)}")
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
        ok = j(C.canon(sk)) == gs[key]
        print(f"{key:18s} examples/{f:22s} {'equal' if ok else 'DIFF'}")
        bad += [] if ok else [key]
    F.parse(EX / "gemm_pack_weight.py")
    print("input-only program parses: gemm_pack_weight.py")
    sys.path.insert(0, str(ROOT / "tw_kernel"))
    from derived import grain                                          # a length that the code of a block cannot take is refused by the generators
    said = [len(grain(EX / "gemm_prefill_packed.py", dict(M=33, N=96, K=k))) for k in (64, 96, 128, 130)]
    print(f"grain: K = 64, 96, 128, 130 of the packed GEMM -> {said} message(s)")
    bad += [] if said == [0, 1, 0, 1] else ["grain"]
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
