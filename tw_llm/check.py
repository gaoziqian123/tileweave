"""Check the block records of the LLM against the serial program.   usage: python3 check.py blocks.json [skeleton.py] [--assume assumed.json]
--assume: operations that have no measured price yet
Exit code 0: passed (questions, if any, are for the human), 1: errors, each one names the block and the item and can be sent back to the LLM as it is."""
import ast
import json
import sys
from pathlib import Path
import common as C

FIELDS = {"name", "reads", "writes", "engine", "work", "memory", "temps", "limits", "questions"}
# fields for the outer code (outer/generate.py); older records have none of them and can only be solved
OUTER = {"transfer": ({"region"}, set()), "matrix": (set(), {"product", "diag", "scale", "products", "each"}), "vector": ({"call"}, set()), "main": ({"call"}, set())}      # needed, optional


def fixed(sk, var):
    """The loop has one block size only and every length is a multiple of it: never a short block."""
    return len(sk.notes.get("SIZES", {}).get(next(t[2] for t in sk.tiles if t[0] == var), [])) == 1


def sizes(sk):
    """Three pairs of block sizes: small, middle, large."""
    if "SIZES" not in sk.notes:
        return (64, 64), (128, 320), (192, 960)
    three = lambda t, d: (lambda g: (g[0], g[len(g) // 2], g[-1]))(sk.notes["SIZES"].get(t[2], d))
    return tuple(zip(*(three(t, d) for t, d in zip(sk.tiles, ((64, 128, 192), (64, 320, 960))))))


def check_products(sk, r, x, buf, number, p):
    """A matrix block with a list of products: {"each": loop variable, "products": [{"dst", "lhs", "rhs", "scale"?}]}; ValueError names what is wrong."""
    each, todo = r.get("each"), C.products(r)
    tiled = {t[0]: t[2] for t in sk.tiles}
    if "product" in r or "diag" in r or "scale" in r:
        raise ValueError("products：和 product、diag、scale 只能用一种写法；常数写在每一项自己的 scale 里")
    loops = each if isinstance(each, list) else [each] if each else []
    if not all(e in tiled and e in x.params if isinstance(e, str) and not e.isdigit() else isinstance(e, (int, str)) and not isinstance(e, bool) and int(e) > 0 for e in loops) or len([e for e in loops if e in tiled]) > 1:
        raise ValueError(f"each：要是这个块签名里的 tiles 循环变量，或者列表，里面是它和整数常数，写的是 {each!r}")
    full = [number(tiled[e]) if e in tiled else int(e) for e in loops]
    runs = [p[e] if e in tiled else int(e) for e in loops]

    def operand(text, role):
        n, cut = C.part(text)
        if n not in (x.writes + list(r["temps"]) if role == "dst" else [w for w in (*x.params, *x.writes) if w not in sk.types] + list(r["temps"])):
            raise ValueError(f"products：{role} 不能是 {n!r}")
        y = buf(n)
        dims = [number(e) for e in y["shape"]]
        lead = [e for e in y["shape"][:-2]]
        if C.lead(lead, loops, tiled) is None:
            raise ValueError(f"products：{n} 的形状 {y['shape']} 应为 {[tiled.get(e, e) for e in loops] + ['行', '列']}" + ("（前面的维依次是 each 里的各项，用满块个数；不随某个常数项变的缓冲可以没有那一维）" if full else ""))
        size = dims[-2:]
        if cut:
            if y["layout"] == "tile_rows_t" or any(a % 32 or b % 32 or not 0 <= a < b <= d for (a, b), d in zip(cut, size)):
                raise ValueError(f"products：{text!r} 的区间要在 {size} 之内、是 32 的倍数；tile_rows_t 的缓冲不能切")
            size = [b - a for a, b in cut]
        return n, y["layout"], size
    made, read, mul, out = set(), set(), 0, 0
    for q in todo:
        if not isinstance(q, dict) or not {"dst", "lhs", "rhs"} <= set(q) <= {"dst", "lhs", "rhs", "scale"}:
            raise ValueError("products：每一项要有 dst、lhs、rhs，可选 scale")
        (d, _, (m, n)), (a, la, (m1, k1)), (c, lc, (k2, n2)) = (operand(q[k], k) for k in ("dst", "lhs", "rhs"))
        if la != "tile_rows" and [m1, k1] != [32, 32] or la == "tile_rows_t":
            raise ValueError(f"products：左矩阵 {q['lhs']} 要按 tile_rows 排，现在是 {la}")
        if lc == "tile_rows" and [k2, n2] != [32, 32]:
            raise ValueError(f"products：右矩阵 {q['rhs']} 要按 tile_cols 或 tile_rows_t 排（只有一个 tile 时 tile_rows 也行），现在是 {lc}")
        if lc == "tile_rows_t":
            k2, n2 = n2, k2
        if k1 != k2 or [m, n] != [m1, n2]:
            raise ValueError(f"products：{q['lhs']} 是 {m1}x{k1}，{q['rhs']} 是 {k2}x{n2}（转置后），{q['dst']} 是 {m}x{n}，乘不起来")
        for w in (a, c):
            if w in r["temps"] and w not in made:
                raise ValueError(f"products：临时缓冲 {w} 还没算出来就用了")
        if d in (a, c) and C.part(q["dst"]) in (C.part(q["lhs"]), C.part(q["rhs"])):
            raise ValueError(f"products：{q['dst']} 不能既是结果又是自己的操作数")
        made.add(d)
        read |= {a, c}
        eval(compile(ast.parse(str(q.get("scale", 1)), mode="eval"), "scale", "eval"), {"__builtins__": {}}, {**p, "sqrt": lambda y: y ** .5})
        mul, out = mul + m * k1 * n // 32 ** 3, out + m * n // 1024
    miss = [w for w in x.params if w not in sk.loopvars() and w not in read | made] + [w for w in (*x.writes, *r["temps"]) if w not in made]
    if miss:
        raise ValueError(f"products：没有用到 {miss}")
    n, v = 1, dict(p)
    for e in runs:
        n *= e
    for op, want in (("tile_mul", mul * n), ("tile_out", out * n)):
        got = sum(eval(str(w["amount"]), C.ENV, v) for w in r["work"] if w["op"] == op)
        if got != want:
            raise ValueError(f"work：{op} 共 {got}，按 products 应是 {want}（each 一共 {n} 遍）" if each else f"work：{op} 共 {got}，按 products 应是 {want}")


def some_shapes(sk): return sk.notes.get("SHAPES") or ((960, 32, 8), (1024, 16, 8), (100, 12, 2))


def samples(sk):
    """Shapes x block sizes x actual lengths (full and short last block) used to evaluate the formulas."""
    for x in some_shapes(sk):
        s = dict(zip(sk.shape, x))
        for a, b in sizes(sk):
            v = sk.scope(s, {sk.tiles[0][2]: a, sk.tiles[1][2]: b})
            for short in (0, 1):
                x = {t[0]: min(v[t[2]], eval(t[1], C.ENV, v)) for t in sk.tiles}
                if short:
                    x = {k: y if fixed(sk, k) else max(1, y - 23) for k, y in x.items()}
                for f, l in ((0, 0), (1, 0), (0, 1)):
                    yield dict(v, **x, first=f, last=l)


def check_outer(sk, info, points):
    """The fields for the outer code; everything else has passed already."""
    err, sizes, tiled = [], sk.sizes(), {t[0]: t[2] for t in sk.tiles}
    owner = {n: b for b, r in info.items() for n in (*r["memory"], *r["temps"])}
    for b, r in info.items():
        x = sk.blocks[b]
        bad = lambda item, text: err.append(f"块 {b}，{item}：{text}")
        if sorted(r["buffers"]) != sorted([*r["memory"], *r["temps"]]):
            bad("buffers", f"应恰好给出 memory 和 temps 里的缓冲：{[*r['memory'], *r['temps']]}")
            continue
        mine = {*x.params, *x.writes, *r["temps"]}                                 # names this block may use
        near = [w for w in (*x.params, *x.writes) if w in owner]                    # its on-chip buffers
        far = [t for t in (*x.params, *x.writes) if t in sk.types]
        loopvars = {v for v in sk.loopvars() if v in x.params}
        try:
            for p in points:
                v, buf = {**p, "sqrt": lambda y: y ** 0.5}, lambda n: C.pick(info[owner[n]]["buffers"][n], p)
                number = lambda e: eval(C.formula(e, sizes), C.ENV, p)
                for n in r["buffers"]:
                    y = buf(n)
                    lay, n_bytes = y.get("layout"), C.TYPES.get(y.get("type"), 0)
                    if not {"shape", "type", "layout"} <= set(y) <= {"shape", "type", "layout", "init"} or lay not in C.LAYOUTS or not n_bytes:
                        raise ValueError(f"buffers.{n}：要有 shape、type（{'、'.join(C.TYPES)}）、layout（{'、'.join(sorted(C.LAYOUTS))}），init 只用于状态")
                    dims = [number(e) for e in y["shape"]]
                    for d in dims:
                        n_bytes *= d
                    want = eval(str({**r["memory"], **r["temps"]}[n]), C.ENV, p)
                    if n_bytes != want:
                        raise ValueError(f"buffers.{n}：形状 {dims} 共 {n_bytes} 字节，和 memory / temps 的 {want} 字节不一致")
                    if lay in C.TILED and (len(dims) < 2 or dims[-2] % 32 or dims[-1] % 32) or lay == "diag" and dims[1:] != [32, 32]:
                        raise ValueError(f"buffers.{n}：{lay} 的形状不对：{dims}")
                    if lay != "rows" and y["type"] != "float16" or ("init" in y) != (n in sk.states and r["engine"] != "matrix"):
                        raise ValueError(f"buffers.{n}：tile 和对角 tile 只能是 float16；init 用于、且只用于向量块或主线程写的状态")
                if "region" in r:
                    if len(far) != 1 or len(near) != 1 or len(r["region"]) != len(sk.types[far[0]][1]):
                        raise ValueError(f"region：要对应唯一的一个 DDR 张量，每一维写一项；张量 {far}，片上缓冲 {near}")
                    got = []
                    for d, e in zip(sk.types[far[0]][1], r["region"]):
                        if isinstance(e, list):
                            C.formula(e[0], sizes | loopvars)
                            got.append(number(e[1]))
                        elif e == ":" or e in tiled and e in x.params:
                            got.append(number(d if e == ":" else tiled[e]))
                        elif e != sk.heads[0] or e not in x.params:
                            raise ValueError(f"region：看不懂 {e!r}")
                    shape = [number(e) for e in buf(near[0])["shape"]]
                    if len(got) != len(shape) or got[:-1] != shape[:-1] or not got[-1] <= shape[-1] < got[-1] + 64:      # a row may be padded to whole vectors
                        raise ValueError(f"region：满块时取 {got}，和缓冲 {near[0]} 的形状不一致")
                if r["engine"] == "matrix" and "products" in r:
                    check_products(sk, r, x, buf, number, p)
                elif r["engine"] == "matrix":
                    use = [*r.get("product", []), *r.get("diag", [])]
                    if sorted(use) != sorted(w for w in x.params if w in owner):
                        raise ValueError(f"product、diag：合起来要恰好用到每个读的缓冲一次，写的是 {use}")
                    if "product" in r:
                        (a, c), (p1, p2) = (buf(n)["layout"] for n in r["product"]), (["tile_rows"], ["tile_cols", "tile_rows_t"])
                        if a not in p1 or c not in p2:
                            raise ValueError(f"product：左矩阵要按 {p1} 排，右矩阵要按 {p2} 之一排，现在是 {a}、{c}")
                        (m, k1), (k2, n) = ([number(e) for e in buf(w)["shape"]] for w in r["product"])
                        if c == "tile_rows_t":
                            k2, n = n, k2
                        if k1 != k2 or [m, n] != [number(e) for e in buf(near[-1])["shape"]]:
                            raise ValueError(f"product：{m}x{k1} 乘 {k2}x{n} 与结果的形状不一致")
                    if "diag" in r and (buf(r["diag"][0])["layout"] != "diag" or buf(r["diag"][1])["layout"] not in C.TILED):
                        raise ValueError("diag：应为 [对角阵, tile 格式的矩阵]")
                    eval(compile(ast.parse(str(r.get("scale", 1)), mode="eval"), "scale", "eval"), {"__builtins__": {}}, v)
                if "call" in r:
                    c = ast.parse(C.pick(r["call"], p), mode="eval").body
                    used = {n.id for a in c.args for n in ast.walk(a) if isinstance(n, ast.Name)} - {"start", "slot", "slots", "layout", "window", *C.FUNCS}
                    miss, extra = (mine - sk.loopvars()) - used, used - mine - sizes
                    if miss or extra:
                        raise ValueError(f"call：没有用到 {sorted(miss)}，不认识 {sorted(extra)}")
        except ValueError as e:
            err.append(f"块 {b}，{e}")
        except (KeyError, TypeError, SyntaxError, AttributeError, NameError, StopIteration) as e:
            err.append(f"块 {b}，外层字段写法不对：{type(e).__name__} {e}")
    if sk.within:
        x = C.pick(info[owner[sk.within[0]]]["buffers"][sk.within[0]], points[0]) if sk.within[0] in owner else {}
        if x.get("type") != "int32" or x.get("layout") != "rows" or len(x["shape"]) != 1:
            err.append(f"buffers.{sk.within[0]}：循环范围要是一维的 int32、rows")
    return err


def check(sk, data):
    err, ask = [], []
    if not isinstance(data, dict) or not isinstance(data.get("blocks"), list) or not all(isinstance(b, dict) for b in data["blocks"]):
        return ['整体：应为 {"blocks": [...]}，每块一个对象'], ask
    got = [str(b.get("name")) for b in data["blocks"]]
    err += [f"块 {n}：缺少记录" for n in sk.blocks if n not in got] + [f"块 {n}：骨架里没有这个块" for n in got if n not in sk.blocks]
    err += [f"块 {n}：记录重复" for n in sk.blocks if got.count(n) > 1]
    points = list(samples(sk))
    on_tiles = set()                                   # buffers the matrix engine touches
    for r in data["blocks"]:
        if r.get("engine") == "matrix":
            on_tiles |= {str(x) for k in ("reads", "writes") if isinstance(r.get(k), list) for x in r[k]}
    outer = any("buffers" in r for r in data["blocks"])
    for r in data["blocks"]:
        b = sk.blocks.get(str(r.get("name")))
        if b is None:
            continue
        bad = lambda item, text: err.append(f"块 {b.name}，{item}：{text}")
        need = FIELDS | ({"parallel"} if r.get("engine") == "vector" else set())
        more, optional = OUTER.get(str(r.get("engine")), (set(), set())) if outer else (set(), set())
        need |= more | ({"buffers"} if outer else set())
        for k in sorted(need - set(r)):
            bad(k, "缺少这一项")
        for k in sorted(set(r) - need - optional):
            bad(k, "多余的项（parallel 只用于 vector 块）")
        if need - set(r):
            continue
        kinds = {k: dict if k in ("memory", "temps") else list for k in FIELDS - {"name", "engine"}}
        wrong = [k for k, t in kinds.items() if not isinstance(r[k], t)]
        wrong += [k for k, f in (("work", {"op", "amount"}), ("limits", {"expr", "reason"})) if k not in wrong and any(not isinstance(x, dict) or set(x) != f for x in r[k])]
        for k in wrong:
            bad(k, "类型或字段不对，见 format.json")
        if wrong:
            continue
        for k, want in (("reads", sk.reads(b)), ("writes", b.writes)):
            if sorted(map(str, r[k])) != sorted(want):
                bad(k, f"与签名不一致，应为 {want}，写的是 {r[k]}")
        want = [w for w in b.writes if w not in sk.tensors]
        if sorted(r["memory"]) != sorted(want):
            bad("memory", f"应恰好给出这些片上缓冲：{want}，写的是 {list(r['memory'])}")
        if str(r["engine"]) not in C.ENGINES:
            bad("engine", f"{r['engine']!r} 不在 {list(C.ENGINES)} 里")
            continue
        sizes, work = sk.sizes(), sk.sizes() | sk.actual(b)

        def values(item, text, names, whole=False, low=0):
            """Evaluate one formula everywhere; None after an error."""
            try:
                e = C.formula(text, names)
                v = [eval(e, C.ENV, p) for p in points]
            except (ValueError, ZeroDivisionError, TypeError) as x:
                return bad(item, str(x))
            for p, x in zip(points, v):
                if x < low or whole and x != int(x):
                    at = {k: p[k] for k in sorted(names) if k in p}
                    return bad(item, f"{text!r} 在 {at} 时等于 {x}，应为{'整数且' if whole else ''}不小于 {low}")
            return v
        if not r["work"]:
            bad("work", "不能为空")
        total = []
        for i, w in enumerate(r["work"]):
            if str(w["op"]) not in sk.ops() or C.OPS[w["op"]][0] != r["engine"]:
                bad(f"work[{i}].op", f"{w['op']!r} 不是 {r['engine']} 引擎的操作；可选 {[o for o, x in sk.ops().items() if x[0] == r['engine']]}")
            total.append(values(f"work[{i}].amount", w["amount"], work))
        if total and all(total) and min(map(sum, zip(*total))) <= 0:
            bad("work", "在某些尺寸下总工作量为 0")
        if r["engine"] == "vector":
            values("parallel", r["parallel"], work, whole=True, low=1)
        for k in ("memory", "temps"):
            for n, e in r[k].items():
                v = values(f"{k}.{n}", e, sizes, whole=True, low=1 if k == "memory" else 0)
                if v and n in on_tiles and any(x % C.TILE_BYTES for x in v):
                    bad(f"{k}.{n}", f"{e!r}：矩阵引擎读写的缓冲必须由完整的 tile 组成（{C.TILE_BYTES} 字节的整数倍），有些尺寸下不是")
                if v and r["engine"] == "transfer" and k == "memory" and all(total) and any(sum(w) * 1024 > x + 1e-6 for x, *w in zip(v, *total)):
                    bad("work", f"搬运量（KiB）超过了目标缓冲 {n} 的大小，检查单位和公式")
        for i, x in enumerate(r["limits"]):
            try:
                e = C.formula(x["expr"], sizes)
                if not all(isinstance(eval(e, C.ENV, p), bool) for p in points):
                    bad(f"limits[{i}]", f"{x['expr']!r} 的值应为 True 或 False")
            except (ValueError, ZeroDivisionError, TypeError) as y:
                bad(f"limits[{i}]", str(y))
        ask += [f"块 {b.name}：{q}" for q in r["questions"]]
    if outer and not err:
        err += check_outer(sk, {r["name"]: r for r in data["blocks"]}, points)
    if not err:
        for s in some_shapes(sk)[:2]:
            if not C.legal(sk, {r["name"]: r for r in data["blocks"]}, dict(zip(sk.shape, s))):
                err.append(f"limits：合在一起后，形状 {dict(zip(sk.shape, s))} 没有任何合法的块大小")
    return err, ask


if __name__ == "__main__":
    if "--assume" in sys.argv:
        C.assume(sys.argv.pop(sys.argv.index("--assume") + 1))
        sys.argv.remove("--assume")
    sk = C.parse(sys.argv[2] if len(sys.argv) > 2 else C.HERE.parent / "examples/fa_prefill.py")
    try:
        data = json.loads(Path(sys.argv[1]).read_text())
    except json.JSONDecodeError as x:
        sys.exit(f"不是合法的 JSON：{x}")
    err, ask = check(sk, data)
    print("\n".join(dict.fromkeys(err)) if err else "检查通过")
    if ask:
        print("要问人的问题：\n" + "\n".join(ask))
    sys.exit(bool(err))
