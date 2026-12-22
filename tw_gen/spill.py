"""Object code of the programs: spill.py <obj dir> <generated C dir> <out json>
 state   registers in the qf32 format that are stored to memory (format lost: wrong sums), from the textual order of definitions within a function
 frame   stack frame of the workers; the queue threads of the runners have 32 KiB
 mixed   the operand mix of the compiler's qfloat fault (pattern of dev-v79-fa-range-20261219/scripts/scan_obj.py)
 memory  a worker that takes memory from the shared pointer"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BIN = os.environ.get("HEXAGON_OBJDUMP") or f"{os.environ.get('HEXAGON_ENV', str(Path.home() / 'hexagon-env'))}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-llvm-objdump"
MIX = r"= vmpy\(v\d+\.qf16,v\d+\.hf\)|= vmpy\(v\d+\.hf,v\d+\.qf16\)|= vmpy\(v\d+\.qf32,v\d+\.sf\)|= vmpy\(v\d+\.sf,v\d+\.qf32\)"
DEF = re.compile(r"\bv(\d+)(?::(\d+))?(?:\.(\w+))? ?= ?(?!.*vmem\(.*\) ?= )")
STORE = re.compile(r"vmemu?\(([^)]*)\)(?::nt)? = v(\d+)(?:\.new)?\b")


def scan(text):
    state, frame, stored = {}, 0, []
    for line in text.splitlines():
        if re.match(r"^[0-9a-f]+ <", line):
            state = {}
        for m in re.finditer(r"allocframe\((?:r29,)?#(\w+)\)|r29 = add\(r29,#-(\w+)\)", line):
            frame = max(frame, int(m[1] or m[2], 0))
        for part in re.sub(r"^\s*[0-9a-f]+:", "", line).strip(" {}\t").split(";"):
            s = STORE.search(part)
            if s:
                new = ".new" in part
                if state.get(int(s[2])) == "qf32" and not new:
                    stored.append(part.strip())
                elif new:
                    stored.append("?" + part.strip()) if state.get(int(s[2])) == "qf32" else None
                continue
            d = DEF.search(part)
            if d:
                for r in (d[1], d[2]):
                    if r:
                        state[int(r)] = d[3]
                if not d[3] and re.search(r"= v(\d+)\b\s*$", part):         # a copy keeps the format
                    state[int(d[1])] = state.get(int(re.search(r"= v(\d+)\b", part)[1]))
    return stored, frame


def one(o, cdir):
    t = subprocess.run([BIN, "-d", "--no-show-raw-insn", str(o)], capture_output=True, text=True, check=True).stdout
    stored, frame = scan(t)
    c = (cdir / f"{o.stem}.c").read_text()
    workers = re.findall(r"static self_status \w+_\d+\(int32_t tid_\d+.*?\n}\n", c, re.S)          # every worker (first parameter tid)
    assert workers, o
    return o.stem, dict(state=len(stored), example=stored[:2], frame=frame, mixed=len(re.findall(MIX, t)), memory=sum(w.count("self_buffer_alloc(") for w in workers), packets=t.count("{"), bytes=o.stat().st_size)


if __name__ == "__main__":
    obj, cdir = Path(sys.argv[1]), Path(sys.argv[2])
    with ThreadPoolExecutor(24) as ex:
        R = dict(ex.map(lambda o: one(o, cdir), sorted(o for o in obj.glob("*.o") if (cdir / f"{o.stem}.c").exists())))
    Path(sys.argv[3]).write_text(json.dumps(R, indent=1) + "\n")
    bad = {k: v for k, v in R.items() if v["state"] or v["mixed"] or v["memory"] or v["frame"] > 24576}
    print("objects", len(R), "flagged", len(bad), "largest frame", max(v["frame"] for v in R.values()))
    for k, v in list(bad.items())[:12]:
        print(" ", k, v)
