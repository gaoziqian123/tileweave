"""Kernel-independent feature format (tileweave design 7.1).

A kernel description (JSON, schema tw-kernel-desc.v1) lists loops, blocks (vector / matrix / transfer / coordinator),
buffers and graph facts, with all sizes as small arithmetic expressions over shape params, tunables and loop
extents.  Nothing in this module or in the format is specific to one kernel.

make_features(desc, shape, tiles, threads=None) -> dict (JSON-serialisable):
  records : one per (loop level, tail/full class chain): {loop, count, blocks:[{name, kind, op, threads, work, size,
            ceil_work, bytes, async}]}   count = number of executions of that loop body in the whole run
  buffers : [{name, bytes, onchip, slots}] ; onchip_total_bytes
  graph   : {overlap_pairs, async_submits_per_iter (innermost loop), async_submits_total, carried_deps}
"""
import json, math
from pathlib import Path

def _ceildiv(a, b): return -(-int(a) // int(b))
def _align_up(a, m): return _ceildiv(a, m) * m
ENV_FUNCS = {"ceildiv": _ceildiv, "align_up": _align_up, "min": min, "max": max, "int": int}

def ev(expr, scope):
    if isinstance(expr, (int, float)): return expr
    return eval(expr, {"__builtins__": {}}, {**ENV_FUNCS, **scope})

def load_desc(path):
    return json.loads(Path(path).read_text())

def _loop_classes(total, tile):
    """(count, extent) classes of a tiled loop: full tiles and one tail."""
    out = []
    full, tail = total // tile, total % tile
    if full: out.append((full, tile))
    if tail: out.append((1, tail))
    return out

def _base_scope(desc, shape, tiles, threads):
    s = dict(shape); s.update(tiles); s.update(desc.get("threads", {}))
    if threads is not None: s.update(threads)
    for k, e in desc.get("derived", {}).items(): s[k] = ev(e, s)
    return s

def buffers_of(desc, shape, tiles, threads=None):
    s = _base_scope(desc, shape, tiles, threads)
    return [dict(name=b["name"], bytes=int(ev(b["bytes"], s)), onchip=bool(b.get("onchip", True)), slots=int(b.get("slots", 1))) for b in desc["buffers"]]

def onchip_bytes(desc, shape, tiles, threads=None, with_extra=True):
    tot = sum(b["bytes"] * b["slots"] for b in buffers_of(desc, shape, tiles, threads) if b["onchip"])
    return tot + (int(desc.get("onchip_extra_bytes", {}).get("value", 0)) if with_extra else 0)

def make_features(desc, shape, tiles, threads=None):
    base = _base_scope(desc, shape, tiles, threads)
    loops = desc["loops"]; by_name = {l["name"]: l for l in loops}
    depth = {}
    def dep(l): return 0 if "parent" not in l else 1 + dep(by_name[l["parent"]])
    for l in loops: depth[l["name"]] = dep(l)
    chain_of = lambda l: ([] if "parent" not in l else chain_of(by_name[l["parent"]])) + [l]
    records = []
    def rec(l, scope, count):
        # scope already contains extents of ancestors; enumerate classes of this loop
        tile = ev(l["tile"], scope); total = ev(l["total"], scope)
        for cnt, ext in _loop_classes(total, tile):
            sc = dict(scope); sc[l["name"]] = ext
            for k, e in l.get("let", {}).items(): sc[k] = ev(e, sc)
            c = count * cnt
            blocks = []
            for b in desc["blocks"]:
                if b["loop"] != l["name"]: continue
                th = int(ev(b["threads"], sc)) if "threads" in b else 1
                d = dict(name=b["name"], kind=b["kind"], op=b["op"], threads=th); d["async"] = bool(b.get("async", False))
                if b["kind"] == "transfer":
                    d.update(work=0, size=1, ceil_work=0, bytes=int(ev(b["bytes"], sc)))
                else:
                    w = int(ev(b["work"], sc)); sz = int(ev(b.get("size", "1"), sc))
                    d.update(work=w, size=sz, ceil_work=_ceildiv(w, th), bytes=0)
                blocks.append(d)
            records.append(dict(loop=l["name"], depth=depth[l["name"]], count=c, extents={k: sc[k] for k in sc if k in by_name}, blocks=blocks))
            for ch in loops:
                if ch.get("parent") == l["name"]: rec(ch, sc, c)
    for l in loops:
        if "parent" not in l: rec(l, dict(base), 1)
    innermost = max(loops, key=lambda l: depth[l["name"]])["name"]
    names_in = {b["name"] for b in desc["blocks"] if b["loop"] == innermost and b.get("async")}
    async_inner = len(names_in)
    async_total = sum(r["count"] for r in records for b in r["blocks"] if b["async"])
    bufs = buffers_of(desc, shape, tiles, threads)
    return dict(kernel=desc["name"], shape=dict(shape), tiles=dict(tiles), records=records, buffers=bufs,
                onchip_total_bytes=onchip_bytes(desc, shape, tiles, threads),
                graph=dict(overlap_pairs=len(desc.get("graph", {}).get("overlap", [])), async_submits_per_iter=async_inner,
                           async_submits_total=async_total, carried_deps=len(desc.get("graph", {}).get("carried", []))))

if __name__ == "__main__":
    import sys
    d = load_desc(Path(__file__).parent / "descriptions" / "fa_prefill.json")
    f = make_features(d, dict(S=1024, H=32, KVH=8), dict(BR=192, BC=320))
    print(json.dumps(f, indent=1)[:3000]); print("onchip", f["onchip_total_bytes"])
