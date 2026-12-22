"""Evaluation of the TileWeave cost model on the measured FA prefill points.
Run:  cd tileweave && ../tilelang/.venv/bin/python -m tw_cost.evaluate      (numpy only; writes results/stage4-cost-model/)
"""
import json, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from . import analytic, learned, data
from .features import load_desc, make_features
from .legal import enumerate_legal, fa_extra, GRID, legal
from .select import top_k

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "stage4-cost-model"
OUTLIER = ("h32k8-s2048", 288, 480)   # measured 143081.75 us, 7x its neighbours (kept in the main run, excluded in a variant)

def feats_for(desc, r): return make_features(desc, dict(S=r["S"], H=r["H"], KVH=r["KVH"]), dict(BR=r["BR"], BC=r["BC"]))

def relerr(pred, y): return np.abs(pred / y - 1)

def loso(rows, feats, y, ceil=True, use_learned=True, extra_eval=None):
    """Leave-one-shape-out.  Returns per-row predictions of the three models and per-shape fitted objects."""
    keys = analytic.coef_keys(feats); T = analytic.build(feats, keys, ceil=ceil)
    shapes = list(OrderedDict.fromkeys(r["key"] for r in rows)); grp = np.array([r["key"] for r in rows])
    P = {m: np.zeros(len(rows)) for m in ("analytic", "ridge", "gbt")}; fitted = {}
    for s in shapes:
        te = grp == s; tr = ~te
        Ttr = {k: (v[tr] if k != "keys" else v) for k, v in T.items()}
        theta = analytic.fit(Ttr, y[tr])
        Xall, pall = learned.residual_features([f for f, t in zip(feats, tr | te)], T, theta)
        resid = np.log(y / pall)
        P["analytic"][te] = pall[te]
        if use_learned:
            rr, alpha = learned.ridge_cv(Xall[tr], resid[tr], list(grp[tr]))
            P["ridge"][te] = pall[te] * np.exp(rr.predict(Xall[te]))
            gb = learned.GBT().fit(Xall[tr], resid[tr]); P["gbt"][te] = pall[te] * np.exp(gb.predict(Xall[te]))
            fitted[s] = dict(theta=theta, ridge=rr, gbt=gb, alpha=alpha)
        else: fitted[s] = dict(theta=theta)
    return P, fitted, keys, T

def summarize(P, y, rows, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    out = {}
    for m, p in P.items():
        e = relerr(p[mask], y[mask]); out[m] = dict(mean=float(e.mean()), max=float(e.max()), n=int(mask.sum()))
    return out

def per_shape_err(P, y, rows):
    shapes = list(OrderedDict.fromkeys(r["key"] for r in rows)); grp = np.array([r["key"] for r in rows]); out = {}
    for s in shapes:
        m = grp == s; out[s] = {k: (float(relerr(p[m], y[m]).mean()), float(relerr(p[m], y[m]).max())) for k, p in P.items()}; out[s]["n"] = int(m.sum())
    return out

def selection_measured(P, y, rows):
    """rank the measured candidates of the held-out shape by each model's LOSO prediction."""
    res = {}
    for s in OrderedDict.fromkeys(r["key"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["key"] == s]; best = min(y[i] for i in idx)
        d = dict(n=len(idx), best_us=float(best), best_tile=min((rows[i] for i in idx), key=lambda r: r["us"]))
        d["best_tile"] = f'BR{d["best_tile"]["BR"]}/BC{d["best_tile"]["BC"]}'
        for m, p in P.items():
            order = sorted(idx, key=lambda i: p[i])
            d[m] = dict(top1_gap=float(y[order[0]] / best - 1), top3_gap=float(min(y[i] for i in order[:3]) / best - 1), top1_tile=f'BR{rows[order[0]]["BR"]}/BC{rows[order[0]]["BC"]}')
        res[s] = d
    return res

def full_legal_pick(desc, rows, y, fitted, T_keys, ceil=True, topk=3, models=("analytic", "ridge", "gbt")):
    """Held-out model (fit without the shape) ranks ALL legal candidates of the shape; report how many of its top picks have a
    measurement and the best measured value among them (unmeasured picks cannot be scored)."""
    meas = {(r["key"], r["BR"], r["BC"]): r["us"] for r in rows}; out = {}
    for s in OrderedDict.fromkeys(r["key"] for r in rows):
        r0 = next(r for r in rows if r["key"] == s); sh = dict(S=r0["S"], H=r0["H"], KVH=r0["KVH"])
        cands = [t for t, ok, _ in enumerate_legal(desc, sh, GRID, [fa_extra]) if ok]
        fl = [make_features(desc, sh, t) for t in cands]; Tc = analytic.build(fl, T_keys, ceil=ceil)
        best = min(r["us"] for r in rows if r["key"] == s); f = fitted[s]
        X, pa = learned.residual_features(fl, Tc, f["theta"])
        preds = dict(analytic=pa)
        if "ridge" in f: preds["ridge"] = pa * np.exp(f["ridge"].predict(X)); preds["gbt"] = pa * np.exp(f["gbt"].predict(X))
        d = dict(n_legal=len(cands))
        for m in models:
            if m not in preds: continue
            tk = top_k(cands, lambda c: preds[m], topk)
            vals = [meas.get((s, c["BR"], c["BC"])) for c, _ in tk]
            d[m] = dict(top=[f'BR{c["BR"]}/BC{c["BC"]}' for c, _ in tk], measured=[v for v in vals], n_measured_in_top3=sum(v is not None for v in vals),
                        top1_gap=(vals[0] / best - 1) if vals[0] is not None else None,
                        top3_best_measured_gap=(min(v for v in vals if v is not None) / best - 1) if any(v is not None for v in vals) else None)
        out[s] = d
    return out

def pct(x): return "n/a" if x is None else f"{100 * x:.1f}%"

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    desc = load_desc(HERE / "descriptions" / "fa_prefill.json")
    rows_all = data.load_measured(); rows = [r for r in rows_all if legal(desc, dict(S=r["S"], H=r["H"], KVH=r["KVH"]), dict(BR=r["BR"], BC=r["BC"]), [fa_extra])[0]]
    res_dropped = [(r["key"], r["BR"], r["BC"], r["us"]) for r in rows_all if r not in rows]
    y = np.array([r["us"] for r in rows]); feats = [feats_for(desc, r) for r in rows]
    res = dict(dropped_illegal=res_dropped, n_rows=len(rows), shapes=list(OrderedDict.fromkeys(r["key"] for r in rows)))
    # legality check against the compiler's own verdicts
    L = data.load_legal_csv(); shp = {x["key"]: dict(S=x["S"], H=x["H"], KVH=x["KVH"]) for x in L}
    agree = sum(legal(desc, shp[x["key"]], dict(BR=x["BR"], BC=x["BC"]), [fa_extra])[0] == (x["legal"] and x["BC"] % 64 == 0) for x in L)
    from .features import onchip_bytes
    vt_exact = sum(onchip_bytes(desc, shp[x["key"]], dict(BR=x["BR"], BC=x["BC"])) == x["vtcm"] for x in L if x["legal"])
    res["legality"] = dict(candidates=len(L), compiler_legal=sum(x["legal"] for x in L), compiler_legal_and_bc64=sum(x["legal"] and x["BC"] % 64 == 0 for x in L), agree=int(agree), vtcm_exact=int(vt_exact),
                           mine_legal=sum(legal(desc, shp[x["key"]], dict(BR=x["BR"], BC=x["BC"]), [fa_extra])[0] for x in L))
    runs = {}
    for name, ceil, excl in (("full", True, False), ("no_ceil", False, False)):
        keep = [i for i, r in enumerate(rows) if not (excl and (r["key"], r["BR"], r["BC"]) == OUTLIER)]
        rr = [rows[i] for i in keep]; yy = y[keep]; ff = [feats[i] for i in keep]
        P, fitted, keys, T = loso(rr, ff, yy, ceil=ceil)
        ins = analytic.fit(T, yy); in_err = relerr(analytic.predict(T, ins), yy)
        run = dict(keys=keys, loso=summarize(P, yy, rr), per_shape=per_shape_err(P, yy, rr), selection=selection_measured(P, yy, rr),
                   insample_analytic=dict(mean=float(in_err.mean()), max=float(in_err.max())), coef_all=dict(zip(keys, map(float, ins))),
                   alpha={s: fitted[s]["alpha"] for s in fitted if "alpha" in fitted[s]})
        if name == "full": run["full_legal"] = full_legal_pick(desc, rr, yy, fitted, keys, ceil=ceil)
        runs[name] = run; print(name, run["loso"], "insample", run["insample_analytic"], f"{time.time() - t0:.0f}s", flush=True)
    res["runs"] = runs
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    write_report(res, rows, y)

def write_report(res, rows, y):
    R = res["runs"]; L = []; w = L.append
    shapes = res["shapes"]; cnt = {s: sum(r["key"] == s for r in rows) for s in shapes}
    w("# TileWeave 代价模型（阶段 4）评测报告\n")
    w("开发期结果，未经审计。全部数字来自 `python -m tw_cost.evaluate` 对已有实测点的离线计算，没有上手机，没有新测量。\n")
    w("## 1. 数据来源\n")
    w(f"- 实测点：`hexagon-build/results/dev-fa-tile-tuning-20261208/search-grid.csv`（副本和 sha256 见 `data/`），fa_prefill 的 (BR, BC) 网格搜索，短协议（2 个进程中位数的中位数），每点 fp64 对拍 PASS。共 128 行，其中 3 行 FAIL 不用（BR512/BC96 h12k2-s1024、BR480/BC480 h16k8-s512 的数值校验失败，BR288/BC480 h32k8-s4096 运行失败），**用于训练和评测的 {res['n_rows']} 个点，{len(shapes)} 个形状**。")
    w("- 合法性：`.../search/legal-set.csv`（编译器给出的判定，1651 个候选，1415 个合法）。")
    w("- 与早先调查的数字对不上的地方：计划文档说“98 个实测点”，这份 CSV 有 125 个通过校验的点，剔除非法配置后 124 个。**早先那 98 点的原始表和拟合脚本没有找到**（`scripts/fit_rule.py` 是 6 系数加法模型的拟合代码，用的是同一份 CSV，它没有留出评测报告，`rule-fit-all.json` 里 train 为空）。所以下面的 3.6% / 7.7% 无法逐点复现，只能与本报告重新算出的数字并列比较。")
    w("- 点数分布：" + "，".join(f"{s}: {cnt[s]}" for s in shapes) + "。其中 h32k8-s2048、h32k8-s4096、h16k8-s512 各有 30 多个点，其余形状只有 3 到 5 个点（只是前沿候选，不是网格全覆盖），选择差距对这些形状几乎没有区分度。")
    w("- 剔除非法配置：BC % 64 != 0 的 4 行（含 h32k8-s2048 BR288/BC480，143081.75 us）不参与训练和评测，见 6.1。剔除后可用点见上。")
    lg = res["legality"]
    w("## 2. 模块与合法性\n")
    w("`features.py` 特征格式和生成；`analytic.py` 解析模型；`learned.py` 岭回归与小树集成残差；`legal.py` + `select.py` 合法取值与取前 k；描述文件 `descriptions/fa_prefill.json`（手工写，格式不含 FA 专用字段）。\n")
    w(f"- 合法性枚举对照编译器：{lg['candidates']} 个候选里编译器判合法 {lg['compiler_legal']} 个；`legal.py`（kernel 描述声明的块倍数 BR:32 / BC:64、BR/BC ≤ S、片上总量 ≤ 8 MiB）判合法 {lg['mine_legal']} 个；编译器合法集 ∩ BC%64==0 共 {lg['compiler_legal_and_bc64']} 个，与 legal.py 判定一致的有 {lg['agree']}/{lg['candidates']} 个。片上字节数公式（各缓冲 × 槽位 + 一个常数 100335）与编译器报告的 vtcm_bytes 在 {lg['vtcm_exact']}/{lg['compiler_legal']} 个合法候选上逐字节相等（含 GQA 组大小 2、4、6 三种）。")
    w("- 额外条件：BC % 64 == 0（softmax 按 64 列一步走），声明在 kernel 描述的 `tile_multiples`，不写死在通用代码里（此前版本误判为不需要，已更正）。")
    dis = lg["candidates"] - lg["agree"]
    if dis: w(f"- **不一致的 {dis} 个**：编译器拒绝的原因是“workspace 超过 runner 容量”，其中 vtcm 字节数略高于 8 MiB 的，我的公式应该一并判非法；若仍不一致，见 results.json 和下面说明。")
    w("")
    w("## 3. 预测误差（留一个形状交叉验证）\n")
    w("每个形状作为留出集；解析系数、岭回归、树都只用其余形状的点拟合；误差为 |预测/实测 − 1|，对所有留出点汇总。残差模型的训练残差是解析模型在训练形状上的样本内残差。\n")
    w("| 变体 | 模型 | 平均 | 最大 | 点数 |"); w("|---|---|---|---|---|")
    names = {"full": "合法点（BC%64==0）", "no_ceil": "去掉取整项"}
    mn = {"analytic": "纯解析", "ridge": "解析 + 岭回归残差", "gbt": "解析 + 树残差"}
    for k in ("full", "no_ceil"):
        for m in ("analytic", "ridge", "gbt"):
            s = R[k]["loso"][m]; w(f"| {names[k]} | {mn[m]} | {pct(s['mean'])} | {pct(s['max'])} | {s['n']} |")
    w("")
    for k in ("full", "no_ceil"):
        s = R[k]["insample_analytic"]; w(f"- 样本内拟合（不留出，纯解析，{names[k]}）：平均 {pct(s['mean'])}，最大 {pct(s['max'])}。")
    w("\n每个形状的留出误差（平均 / 最大）：\n")
    w("| 形状 | 点数 | 纯解析 | + 岭回归 | + 树 |"); w("|---|---|---|---|---|")
    for s in shapes:
        d = R["full"]["per_shape"][s]; w(f"| {s} | {d['n']} | " + " | ".join(f"{pct(d[m][0])} / {pct(d[m][1])}" for m in ("analytic", "ridge", "gbt")) + " |")
    w("")
    w("## 4. 选择差距（留出形状，只在有实测的候选里排序）\n")
    w("差距 = 模型第 1 名（或前 3 名里实测最好的）的实测时间 / 该形状实测最优 − 1。候选只限已有测量的点，且这些点本身是前沿加网格抽样，不是全部合法候选。\n")
    for k in ("full",):
        w(f"### {names[k]}\n")
        w("| 形状 | 有实测的候选数 | 实测最优 | 解析 top1 | 解析 top3 | 岭回归 top1 | 岭回归 top3 | 树 top1 | 树 top3 |"); w("|---|---|---|---|---|---|---|---|---|")
        sel = R[k]["selection"]; agg = {m: ([], []) for m in ("analytic", "ridge", "gbt")}
        for s in shapes:
            d = sel[s]; cells = []
            for m in ("analytic", "ridge", "gbt"):
                cells += [pct(d[m]["top1_gap"]), pct(d[m]["top3_gap"])]; agg[m][0].append(d[m]["top1_gap"]); agg[m][1].append(d[m]["top3_gap"])
            w(f"| {s} | {d['n']} | {d['best_tile']} {d['best_us']:.0f} us | " + " | ".join(cells) + " |")
        w("| 平均 | | | " + " | ".join(pct(float(np.mean(agg[m][i]))) for m in ("analytic", "ridge", "gbt") for i in (0, 1)) + " |")
        w("| 最大 | | | " + " | ".join(pct(float(np.max(agg[m][i]))) for m in ("analytic", "ridge", "gbt") for i in (0, 1)) + " |")
        w("")
    w("### 在全部合法候选里排序（留出形状，模型没见过该形状）\n")
    w("模型对该形状全部合法候选（共 1081 个合法候选里属于该形状的）排序，看前 3 名里有几个有实测值。没有实测的候选无法打分，这里如实记为“未测”，**不能把它当成已验证的选择结果**。\n")
    w("| 形状 | 合法候选数 | 模型 | top3 | top3 里有实测 | top1 差距 | top3 实测最好的差距 |"); w("|---|---|---|---|---|---|---|")
    for s in shapes:
        d = R["full"]["full_legal"][s]
        for m in ("analytic", "ridge", "gbt"):
            e = d[m]; w(f"| {s} | {d['n_legal']} | {mn[m]} | {', '.join(e['top'])} | {e['n_measured_in_top3']}/3 | {pct(e['top1_gap'])} | {pct(e['top3_best_measured_gap'])} |")
    w("")
    w("## 5. 去掉取整项的消融\n")
    a, b = R["full"]["loso"]["analytic"], R["no_ceil"]["loso"]["analytic"]
    w(f"- 纯解析模型留一形状误差：带取整项 平均 {pct(a['mean'])} / 最大 {pct(a['max'])}；去掉取整项（向量块时间改用 份数/线程数 不取整）平均 {pct(b['mean'])} / 最大 {pct(b['max'])}。")
    w(f"- 样本内：带 {pct(R['full']['insample_analytic']['mean'])}，不带 {pct(R['no_ceil']['insample_analytic']['mean'])}。")
    sa, sb = R["full"]["selection"], R["no_ceil"]["selection"]
    w(f"- 选择差距（解析模型 top1 在各形状上的平均）：带取整项 {pct(float(np.mean([sa[s]['analytic']['top1_gap'] for s in shapes])))}，不带 {pct(float(np.mean([sb[s]['analytic']['top1_gap'] for s in shapes])))}；top3：{pct(float(np.mean([sa[s]['analytic']['top3_gap'] for s in shapes])))} 对 {pct(float(np.mean([sb[s]['analytic']['top3_gap'] for s in shapes])))}。")
    w("- 早先调查的数字（98 点，6 系数加法模型，3.6% 对 7.7%）是另一种模型形式和另一批点，不能与上面直接比较。\n")
    w("## 6. 学习残差有没有改善\n")
    f = R["full"]["loso"]
    imp = [m for m in ("ridge", "gbt") if f[m]["mean"] < f["analytic"]["mean"]]
    pass
    w(f"- 合法点上：纯解析 {pct(f['analytic']['mean'])} / {pct(f['analytic']['max'])}，岭回归 {pct(f['ridge']['mean'])} / {pct(f['ridge']['max'])}，树 {pct(f['gbt']['mean'])} / {pct(f['gbt']['max'])}（平均 / 最大，留一形状）。" + ("学习残差的平均误差没有低于纯解析，**没有改善**。" if min(f['ridge']['mean'], f['gbt']['mean']) >= f['analytic']['mean'] else "有一个学习残差的平均误差低于纯解析，但要结合选择差距（第 4 节）和样本量判断，不能据此宣称有用。"))
    w(f"- 样本只有 {res["n_rows"]} 点、9 个形状（其中 6 个形状点数 ≤ 5），残差模型在这个样本量下可能欠定；这只是可能的解释，没有单独验证。")
    w("")
    w("## 6.1 BC % 64 != 0 的配置是非法的（此前把它们当离群点/悬崖，已更正）\n")
    w("kernel 的 softmax 按 64 列一步走（`fa_prefill/kernel.py` 的 `for c in H.unroll(0, BC, 64)`），BC % 64 != 0 时最后一步越过 BC 宽的平面，编译能过但结果错或异常慢；依据 `hexagon-build/results/dev-fa-tile-tuning-20261208/REPORT.md` 第 3 节。“能编译且容量够”不是充分条件。search-grid.csv 里 BC % 64 != 0 的只有 4 行（BC96 一行、BC480 三行）：h12k2-s1024 BR512/BC96（校验 FAIL）、h16k8-s512 BR480/BC480（校验 FAIL）、h32k8-s4096 BR288/BC480（运行失败）、h32k8-s2048 BR288/BC480（143 ms，约为邻近候选的 7 倍）。这 4 行都不是模型表达不了的悬崖，而是非法配置：约束写在 kernel 描述的 `tile_multiples`（BC: 64），`legal.py` 通用地读取它。其中 3 行本来就不在可用的 125 点里，第 4 行（s2048 BR288/BC480）被本次评测剔除，可用点为 " + str(res["n_rows"]) + " 个。之前的报告把它当作模型无法表达的悬崖是错的。选择流程仍需把前几名上真机实测。\n")
    w("## 7. 没做、以及需要的新实测\n")
    w("- **跨算子验证没有做**：现有实测只有 fa_prefill 一个算子（9 个形状）。设计文档 7.1 要求的“留出整个算子”评测无法进行，上面所有“留出”都只是留出形状，代价模型能否跨算子泛化**没有证据**。")
    w("- 系数是按 (block 种类, 操作) 挂的，但这份数据里 HMX 项（matrix:hmx_tile）和 softmax 项（vector:softmax）以及 prepare_kv 在所有点上都同时出现，系数只能整体拟合，不能证明它们能搬到别的算子（计划 12.2 已指出）。")
    w("- 需要的新实测（建议，未执行）：至少再有两个有块大小自由度的算子，最好各自覆盖不同的矩阵/向量比例：")
    w("  - GEMM prefill：约 3 个形状（M、N、K 各不同）× 每形状 20–30 个 (BM, BN, BK/槽位数) 候选，约 60–90 点；")
    w("  - 另一个至少有一个向量块的算子（例如带归一化的 matmul 或 FA decode 的 split 版本）：同样约 60–90 点；")
    w("  - 评测方式：留出一个整算子，用其余算子拟合（解析系数与残差模型），在留出算子上报告预测误差和 top1/top3 差距；FA prefill 另补 6 个点数少的形状到每形状约 15–20 点，使选择差距有区分度；")
    w("  - 每个点要记录分段耗时（每个 block），才能检验按 (kind, op) 挂系数这一假设，而不只是整体时间。")
    w("- 生成器目前还不能自动导出描述文件，`descriptions/fa_prefill.json` 是对照 kernel.py 手工写的；格式能否覆盖别的算子（多层循环不是一条链、条件执行的 block，例如 prepare_k 只在 q_start==0 或 seq>BC 时执行，目前被忽略）没有验证。")
    w("- 取前 k 个后上真机的“前 3 名与最优差 ≤ 0.6%”这个早先结论，在本报告的数据上只能在已有测量的候选里复核（第 4 节），不能在全部合法候选上复核。\n")
    w("## 8. 文件\n")
    w("`tileweave/tw_cost/{features,analytic,learned,legal,select,data,evaluate}.py`，`descriptions/fa_prefill.json`；结果：`results.json`、`REPORT.md`、`data/`。")
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")

if __name__ == "__main__":
    if "--report-only" in sys.argv:
        rows = data.load_measured(); write_report(json.loads((OUT / "results.json").read_text()), rows, np.array([r["us"] for r in rows]))
    else: main()
