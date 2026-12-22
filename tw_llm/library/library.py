"""Block library.  The address is the path of the entry, so a lookup opens one file and never reads the others.
usage: python library.py find <answer.json> [hardware]                          one line per block: hit with its code and price, or miss
       python library.py add <address record .json> <code .py> <spec .json> <source>   after the numerics check; the price comes from the block information in the spec
       python library.py measured <address record .json> <spec .json> <pack dir>       the fastest implementation that price.py accepted, with the price from the phone
       python library.py ops                                                           the operations that "measured" brought in, as rows for hardware.md"""
import hashlib
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "address"), str(HERE.parent)]
from address import address  # noqa: E402
import common as C  # noqa: E402

HARDWARE, ROOT = C.HARDWARE, HERE.parents[2]
# operation -> (unit, kind of vector work whose slowdown next to the matrix engine is used (assumed, not measured for the block itself), amount if the one in the spec does not fit)
UNIT = {"scan_64": ("主线程看 1 行里的 64 个 float16，判断有没有大于界限的", "main", None), "softmax_nomask_group": ("没有 mask 的在线 softmax 中，64 行一组的固定开销。一组不能再拆给两个线程", "softmax", None),
        "softmax_nomask_cell": ("没有 mask 的在线 softmax 中，64 行 × 64 列的主体计算；列数不满 64 按 64 算。块大小在列方向必须是 64 的倍数", "softmax", None),
        "norm_kib_ddr": ("把 tile 格式的 float16 逐行除以一个数，转成 float32 直接写到 DDR，2 行一份。按写出的数据量算，1 KiB；每行不足 512 字节按 512 字节算", "unpack", "2 * max(cols * 4, 512) / 1024")}


def place(record):
    """Address -> directory; every character that a file name cannot hold gets its own replacement."""
    op, rest = address(record).split("/", 1)
    return HERE / "entries" / op / re.sub(r"[^\w.+\-]", lambda m: f"~{ord(m[0]):x}", rest)


def find(record, hardware=HARDWARE):
    f = place(record) / "entry.json"
    if not f.exists():
        return None
    e = json.loads(f.read_text())
    return e if hardware in e["price"] else {**e, "unpriced": True}


WEIGHT = {"op": .25, "formula": .15, "in": .25, "out": .25, "use": .05, "reorder": .05}
ENOUGH = .6


def split(a):
    """address text -> its six fields"""
    op, f, io, use, reorder = a.split("/")
    return {"op": op, "formula": f, "in": io.split(">")[0].split("+"), "out": io.split(">")[1].split("+"), "use": use, "reorder": reorder}


def dice(x, y):
    x, y = Counter(x), Counter(y)
    return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))


def formats(x, y):
    """Best pairing of two lists of formats.  A different arrangement counts nothing: that code is written differently."""
    one = lambda p, q: (p.split(".")[0] == q.split(".")[0]) * (.5 + .3 * (p.split(".")[1][:3] == q.split(".")[1][:3]) + .2 * (("@" in p) == ("@" in q)))
    x, y = sorted((x, y), key=len)
    return max(sum(one(p, q) for p, q in zip(x, o)) for o in itertools.permutations(y, len(x))) / len(y)


def score(a, b):
    """How alike two addresses are, 0 to 1, and the fields in which they differ."""
    a, b = split(a), split(b)
    words = lambda f: re.findall(r"[a-z]{2,}|\^-?\d+|[*+]|-1", f) + ["value"]
    part = {"op": 1. if a["op"] == b["op"] else .5 * (a["op"].split("_")[0] == b["op"].split("_")[0]), "formula": dice(words(a["formula"]), words(b["formula"])),
            "in": formats(a["in"], b["in"]), "out": formats(a["out"], b["out"]), "use": float(a["use"] == b["use"]), "reorder": float(a["reorder"] == b["reorder"])}
    return round(sum(WEIGHT[k] * v for k, v in part.items()), 3), {k: [b[k], a[k]] for k in part if a[k] != b[k]}


def near(record, top=1):
    """No exact entry: the most similar ones as (score, entry directory, {field: [in the library, wanted]}).  Only addresses are compared, no code is read."""
    a = address(record)
    rows = [(*score(a, json.loads(f.read_text())["address"]), f.parent) for f in sorted((HERE / "entries").glob("*/*/entry.json"))]
    return sorted(((s, d, diff) for s, diff, d in rows), key=lambda r: -r[0])[:top]


def add(record, code, spec, source, hardware=HARDWARE, price=None, measured=None):
    """One entry per address.  price: basic operation -> coefficient in the calibration table, or us per unit if the block was measured alone;
    an operation without either has to be measured first."""
    d, spec = place(record), json.loads(Path(spec).read_text())
    if (d / "entry.json").exists():
        raise SystemExit(f"already there: {d}")
    ops = [w["op"] for w in spec["block_info"]["work"]]
    if measured and set(ops) != set(measured["ops"]):              # price.py had to change the unit
        ops = list(measured["ops"])
        spec["block_info"]["work"] = [{"op": o, "amount": UNIT[o][2]} for o in ops]
        spec["block_info_names"] = re.sub(r"\w+ 的 1 个单位是.*", "；".join(f"{o} 的 1 个单位：{UNIT[o][0]}" for o in ops), spec["block_info_names"])
    missing = [o for o in ops if o not in C.OPS]
    if missing and not measured or measured and len(missing) < len(ops):
        raise SystemExit("these operations have a price already" if measured else f"no price for {missing}: measure the block alone first")
    price = price or {o: C.OPS[o][1] for o in ops}
    d.mkdir(parents=True)
    (d / "code.py").write_text(Path(code).read_text())
    (d / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    (d / "entry.json").write_text(json.dumps({"address": address(record), "source": source, "price": {hardware: price}, **({"measured": {hardware: measured}} if measured else {})}, ensure_ascii=False, indent=1))
    return d


def add_measured(record, spec, pack):
    pack, block = Path(pack).resolve(), json.loads(Path(spec).read_text())["block"]
    price, made = (json.loads((pack / f).read_text()) for f in ("price.json", "summary.json"))
    good = {g: r for g, r in price["implementations"].items() if r["block"] == block and r["ok"]}
    if price["trouble"] or not good:
        raise SystemExit(f"no accepted price for {block}: {price['trouble']}")
    g = min(good, key=lambda x: good[x]["time_over_fastest"])
    code, r = Path(made["implementations"][g]["folder"]) / f"{block}.py", good[g]
    if hashlib.sha256(code.read_bytes()).hexdigest() != made["implementations"][g]["code_sha256"]:
        raise SystemExit(f"{code} is not the code that was measured")
    m = dict(phone=made["phone"], sessions=[str((pack / "sessions" / s).relative_to(ROOT)) for s in price["sessions"]], implementation=g, max_held_error=r["max_held_error"],
             ops={o: dict(unit=UNIT[o][0], contention=UNIT[o][1]) for o in r["price"]})
    return add(record, code, spec, f"{block} ({code.relative_to(HERE.parent)})", price=r["price"], measured=m)


if __name__ == "__main__":
    if sys.argv[1] == "find":
        hw = (sys.argv[3:] or [HARDWARE])[0]
        for r in json.load(open(sys.argv[2])):
            e = find(r, hw)
            if e:
                print(r["id"], f"hit 1.0 {e['source']}", f"unpriced on {hw}" if "unpriced" in e else e["price"][hw])
                continue
            s, d, diff = near(r)[0]
            print(r["id"], f"near {s}" if s >= ENOUGH else f"none {s}", json.loads((d / "entry.json").read_text())["source"], json.dumps(diff, ensure_ascii=False))
    elif sys.argv[1] == "ops":
        for f in sorted((HERE / "entries").glob("*/*/entry.json")):
            for o, x in json.loads(f.read_text()).get("measured", {}).get(HARDWARE, {"ops": {}})["ops"].items():
                print(f"| `{o}` | {C.OPS[o][0]} | {x['unit']} |")
    elif sys.argv[1] == "measured":
        print(add_measured(json.load(open(sys.argv[2])), *sys.argv[3:5]))
    else:
        print(add(json.load(open(sys.argv[2])), *sys.argv[3:6]))
