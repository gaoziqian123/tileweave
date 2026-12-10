"""Rule ablation (not part of the generator): switch one numbered rule off at a time, for every kernel.

usage: python3 -m tw.ablate OUT_ROOT [JOBS]      (python3 -m tw.ablate OUT_ROOT summary: rewrite summary.txt only)

For each rule that has an off switch and each kernel: generate with `--off RULE`; when the generated entry
differs from the default one, compile it on the host.  Writes OUT_ROOT/ablation.json and prints one line per
(rule, kernel) whose output changed.  Rules without a switch (dependency semantics, checks, the forms of
emission that have no alternative) are listed with the kernels they fire on, from rules.json."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = os.environ.get("TILELANG_ROOT", "../tilelang")
KERNELS = ["gemm_prefill", "gemm_prefill_packed", "gemm_pack_weight", "gemm_decode", "fa_decode", "fa_prefill",
           "gdn_decode", "gdn_prefill", "kda_prefill", "mamba2_prefill", "dsa_indexer"]
ENTRY = {"dsa_indexer": "dsa_indexer_prefill"}
SWITCHED = ["S1", "S2", "S4", "S8", "S10", "S11", "S12", "S15", "S16", "S17", "F1", "F1b", "F2", "T1",
            "E6", "E6b", "E11", "E11b", "E11c", "E12", "E14", "E15", "E17", "E17b", "E19", "E20"]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{HERE.parent}:{T}:{T}/3rdparty/tvm/python", TVM_LIBRARY_PATH=f"{T}/build/lib")


def generate(kernel, out, off=None):
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["python3", "-m", "tw.build", "generate", f"tw/examples/{kernel}.py", "--config", f"tw/configs/{kernel}.json", "--out", str(out)]
    done = subprocess.run(cmd + (["--off", off] if off else []), cwd=HERE.parent, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    (out / "generate.log").write_text(done.stdout + done.stderr)
    return done.returncode == 0, (done.stderr.strip().splitlines() or [""])[-1]


def compile_generated(kernel, out):
    case = HERE / "configs" / f"{kernel}.case.json"
    entry = ENTRY.get(kernel, kernel)
    if case.exists():
        cmd = [f"{T}/.venv/bin/python", "-B", "-m", "tw.compile_file", str(out / "kernel.py"), entry, str(case), str(out / "c")]
    else:
        cmd = [f"{T}/.venv/bin/python", "-m", "tw.build", "compile", str(out / "kernel.py"), "--entry", entry, "--specs-from", kernel, "--out", str(out / "c")]
    done = subprocess.run(cmd, cwd=HERE.parent, capture_output=True, text=True, env=ENV)
    (out / "compile.log").write_text(done.stdout + done.stderr + f"\nexit code {done.returncode}\n")
    lines = sum(1 for _ in open(out / "c" / "generated.c")) if (out / "c" / "generated.c").exists() else None
    return done.returncode, lines


def write_summary(root):
    """OUT_ROOT/summary.txt from OUT_ROOT/ablation.json: one line per rule (where it fires, what switching it off
    changes), then one line per (rule, kernel) run."""
    data = json.loads((root / "ablation.json").read_text())
    lines = ["rule | switch | fires on (default generation) | output changes when off | rejected when off"]
    for rule, row in data["rules"].items():
        lines.append(f"{rule} | {'yes' if row['switch'] else 'no'} | {', '.join(row['fires_on']) or '-'} | "
                     f"{', '.join(row['changes']) or '-'} | {', '.join(row['rejected']) or '-'}")
    lines.append("")
    lines += [f"{key} {row}" for key, row in data["runs"].items() if row["result"] != "same"]
    (root / "summary.txt").write_text("\n".join(lines) + "\n")


def main():
    if sys.argv[2:] == ["summary"]:        # only rewrite summary.txt from an existing ablation.json
        return write_summary(Path(sys.argv[1]).resolve())
    root, jobs = Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else 4
    base, fired = {}, {}
    for k in KERNELS:
        ok, message = generate(k, root / "default" / k)
        assert ok, (k, message)
        base[k] = (root / "default" / k / "kernel.py").read_text()
        fired[k] = json.loads((root / "default" / k / "rules.json").read_text())["fired"]
    rows, todo = {}, []
    for rule in SWITCHED:
        for k in KERNELS:
            out = root / rule / k
            ok, message = generate(k, out, rule)
            if not ok:
                rows[f"{rule} {k}"] = dict(result="rejected", detail=message[:200])
            elif (out / "kernel.py").read_text() != base[k]:
                entry = lambda text: sum(1 for line in text.split("@H.prim_func")[-1].splitlines() if line.strip())
                rows[f"{rule} {k}"] = dict(result="changed", entry_lines=[entry(base[k]), entry((out / "kernel.py").read_text())])
                todo.append((rule, k, out))
            else:
                for path in out.iterdir():       # identical output: keep nothing
                    path.unlink()
                out.rmdir()
    with ThreadPoolExecutor(jobs) as pool:
        for (rule, k, out), (code, lines) in zip(todo, pool.map(lambda t: compile_generated(t[1], t[2]), todo)):
            rows[f"{rule} {k}"].update(compile_exit=code, c_lines=lines)
    every = sorted({r for k in KERNELS for r in fired[k]} | set(SWITCHED), key=lambda r: (r[0], int("".join(c for c in r if c.isdigit())), r))
    table = {r: dict(fires_on=[k for k in KERNELS if r in fired[k]], switch=r in SWITCHED,
                     changes=[k for k in KERNELS if rows.get(f"{r} {k}", {}).get("result") == "changed"],
                     rejected=[k for k in KERNELS if rows.get(f"{r} {k}", {}).get("result") == "rejected"]) for r in every}
    (root / "ablation.json").write_text(json.dumps(dict(rules=table, runs=rows), indent=1) + "\n")
    write_summary(root)
    for key, row in rows.items():
        print(key, row)


if __name__ == "__main__":
    main()
