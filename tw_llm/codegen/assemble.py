"""Put the six block bodies into the outer code of fa_prefill_v5 -> one complete kernel.
usage: python assemble.py <dir with <block>.py> <out kernel.py> [--only <block>]     --only: this block from the directory, the others hand-written
Exit 1: a block file breaks the rules of fill_prompt.md; the message names the block and can be sent back as it is."""
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HAND = HERE.parent / "reference/blocks"
V5 = Path(os.environ.get("TILELANG_ROOT", HERE.parents[2] / "tilelang")) / "examples/hexagon/fa_prefill_v5/kernel.py"
V5_SHA = "a14da0d0"
NAMES = ["layout_q", "layout_k", "layout_v", "softmax", "invert_sums", "convert_out"]
# bodies of v5 that go away: the six blocks and the older variants of softmax
DROP = ["build_inverse_diagonal", "pexp2", "softmax_body", "softmax_quad_body", "softmax_quad_loop_body", "softmax_quad_tv_body", "softmax_worker",
        "prepare_q", "prepare_k", "prepare_v", "prepare_kn", "store_output"]


def spec(name):
    return json.loads((HERE / f"blocks/{name}.json").read_text())


def check(name, text):
    """Rules that need no compiler: the given signatures, helpers with the right prefix, nothing at module level."""
    try:
        tree = ast.parse(text)
    except SyntaxError as x:
        return [f"第 {x.lineno} 行语法错误：{x.msg}"]
    want = {re.search(r"def (\w+)", f["signature"])[1]: ast.parse(f["signature"] + "\n    pass").body[0] for f in spec(name)["functions"]}
    err, got = [], {}
    for n in tree.body:
        if not isinstance(n, ast.FunctionDef):
            err.append(f"第 {n.lineno} 行：文件里只能有函数定义，不能有 {ast.unparse(n)[:60]!r}")
            continue
        got[n.name] = n
        if n.name not in want and (not n.name.startswith(tuple(f"{w}_" for w in want)) or [ast.unparse(d) for d in n.decorator_list] != ["H.inline"]):
            err.append(f"第 {n.lineno} 行：辅助函数 {n.name} 要用 @H.inline，名字以 {' 或 '.join(f'{w}_' for w in want)} 开头")
    for w, f in want.items():
        if w not in got:
            err.append(f"缺少函数 {w}")
        elif [ast.unparse(x) for x in (got[w].args, *got[w].decorator_list)] != [ast.unparse(x) for x in (f.args, *f.decorator_list)]:
            err.append(f"函数 {w} 的装饰器或参数与给定的签名不同")
    return err


def assemble(folder, out, only=None):
    src = V5.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(V5_SHA), "fa_prefill_v5 changed"
    lines, fns = src.splitlines(), {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    spans = {n: (fns[n].decorator_list[0].lineno - 1, fns[n].end_lineno) for n in DROP}
    at, gone = min(a for a, _ in spans.values()), {i for a, b in spans.values() for i in range(a, b)}
    text, where, bad = "\n".join(lines[:at]) + "\n", [], []
    for n in NAMES:
        f = (Path(folder) if only in (None, n) else HAND) / f"{n}.py"
        if not f.exists():
            bad.append(f"块 {n}：没有文件 {f.name}")
            continue
        body = f.read_text().strip() + "\n"
        bad += [f"块 {n}：{e}" for e in check(n, body)]
        where.append(dict(block=n, first=text.count("\n") + 1, lines=body.count("\n")))
        text += body + "\n\n"
    if bad:
        return bad
    rest = "\n".join(l for i, l in enumerate(lines) if i >= at and i not in gone) + "\n"
    rest, k = re.subn(r"gqa, mshare, fexp, quad, sloop\)", "gqa)", rest)            # the softmax block has no variant switches
    assert k >= 4
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text + re.sub(r"\n{4,}", "\n\n\n", rest))
    Path(out).with_suffix(".map.json").write_text(json.dumps(where))
    return []


if __name__ == "__main__":
    a = sys.argv[1:]
    only = a[a.index("--only") + 1] if "--only" in a else None
    if only not in (None, *NAMES):
        sys.exit(f"没有块 {only}，可选 {NAMES}")
    bad = assemble(a[0], a[1], only)
    print("\n".join(bad) if bad else f"OK {a[1]}")
    sys.exit(bool(bad))
