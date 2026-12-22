"""Test blocks and reference addresses, written before any answer was seen.  -> ../../address/runs/blocks-orig.json, reference.json
src = where the block comes from; same = blocks that one piece of code can serve; trap = differs from the named block in one thing."""
import json, random, sys
from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parents[1] / "address"; sys.path.insert(0, str(A)); from address import address
B = []
def b(name, src, sig, data, prompt, op, f, i, o, use="none", reorder="no", **k): B.append(dict(name=name, src=src, signature=sig, data=data, prompt=prompt, ref={"op": op, "formula": f, "in": i.split(), "out": o.split(), "use": use, "reorder": reorder}, **k))
b("layout_q", "fa_prefill", 'layout_q(q_raw, q_rows) -> "q_tiles"', "q_raw 在片上，普通行格式 float16，先 head 后 token", "把 Q 重排成矩阵引擎的左矩阵。先按 token、再按组内 head 交错排行：同一个 token 的几个 head 的行挨在一起。tile 按行优先排列。行数不是 tile 整数倍时补齐。", "map", "a", "row.f16", "tile.f16", "lhs", "yes")
b("layout_k", "fa_prefill", 'layout_k(k_raw, kv_rows) -> "k_tiles"', "k_raw 在片上，普通行格式 float16", "把 K 转置并重排成 tile，作为 Q·K^T 的右矩阵。最后一块不满时补零。", "map", "a", "row.f16", "tile.f16", "rhs_t")
b("layout_v", "fa_prefill", 'layout_v(v_raw, kv_rows) -> "v_tiles"', "v_raw 在片上，普通行格式 float16", "把 V 重排成 tile，作为 P·V 的右矩阵，不转置，tile 按列优先排列。最后一块不满时补零。", "map", "a", "row.f16", "tile.f16", "rhs")
b("softmax", "fa_prefill", 'softmax(scores, mask_block, maxima, sums, q_rows, kv_rows) -> "probs, rescale, maxima, sums"', "scores 是 tile 格式 float16；mask_block 是普通行格式 float16；都在片上", "在线 softmax：K/V 是一段一段来的，每行记住到目前为止的最大值 maxima 和指数和 sums（都是 float32）。对这一段分数：加 mask，求每行最大值并和旧的 maxima 取大者，减去它再取指数，得到 probs（格式同 scores）。最大值变大时，以前的和要乘一个缩放系数；更新 maxima 和 sums。每行的缩放系数写到 rescale，它是对角阵，只存对角线上的 tile（float16），给下一步的矩阵引擎用。", "softmax_online", "a+b", "tile.f16 row.f16 vec.f32 vec.f32", "tile.f16 diag.f16 vec.f32 vec.f32")
b("invert_sums", "fa_prefill", 'invert_sums(sums, q_rows) -> "inverse"', "sums 在片上，每行一个 float32", "所有 K/V 段处理完后，对每行的 sums 取倒数，写成只存对角 tile 的对角阵（float16）。", "map", "1/a", "vec.f32", "diag.f16")
b("convert_out", "fa_prefill", 'convert_out(out_tiles, q_rows) -> "out_stage"', "out_tiles 在片上，同一个 token 的几个 head 的行挨在一起", "把结果从 tile 格式的 float16 转成普通行格式的 float32，放在片上，排列和输出张量一致（先 head 后 token）。同一个 token 的几个 head 由同一个线程处理。", "map", "a", "tile.f16", "row.f32", "none", "yes")
b("layout_x", "gemm_prefill", 'layout_x(X, rows) -> "x_tiles"', "X 在 DDR，普通行格式 float16", "把 X 的这一段 token（每行 K 个 float16）重排成矩阵引擎的左矩阵，tile 按行优先排列。行数不是 tile 整数倍时补零。片上放不下整段的原始数据，所以由各个线程自己边从 DDR 取、边重排：一次 2 行，每个线程有两份 2 行大小的片上临时缓冲交替使用。", "map", "a", "row.f16@ddr", "tile.f16", "lhs")
b("store_y", "gemm_prefill", 'store_y(acc, rows, cols) -> "Y"', "acc 在片上；Y 在 DDR", "把这一块结果从 tile 格式的 float16 转成普通行格式的 float32，由线程直接写到 DDR 的输出张量，不在片上暂存。一次处理 2 行。", "map", "a", "tile.f16", "row.f32@ddr")
b("pack_weight", "gemm_prefill", 'pack_weight(w_raw, cols) -> "w_tiles"', "w_raw 在片上，普通行格式 float16，每行对应一个输出列", "把这一段权重做成 X·W^T 的右操作数：转置后按矩阵引擎的 tile 存放。", "map", "a", "row.f16", "tile.f16", "rhs_t", same="layout_k")
b("add_mask_out", "dsa_indexer", 'add_mask_out(score_tiles, mask, rows) -> "result"', "score_tiles 在片上，tile 格式 float16；mask 在 DDR，普通行格式 float16；result 在 DDR", "把分数转成 float32，逐元素加上 mask，按普通行格式直接写到 DDR 的输出里。", "map", "a+b", "tile.f16 row.f16@ddr", "row.f32@ddr")
b("combine_out", "gdn_prefill", 'combine_out(inter, intra, rows) -> "out_rows"', "inter、intra 在片上，都是 tile 格式 float16", "把块间结果和块内结果逐元素相加，再乘上固定的缩放系数 1/sqrt(D)，存成片上的普通行格式 float32。", "map", "(a+b)*s", "tile.f16 tile.f16", "row.f32")
b("step_sums", "mamba2_prefill", 'step_sums(dt, bias, A, rows) -> "cum"', "dt 在片上，普通行格式 float32，一行一个 head、一列一个 token；bias 和 A 每个 head 一个 float32", "先算每个 token 的步长 softplus(dt + bias)，乘上 A，再沿 token 方向做前缀和，存成普通行格式 float32。", "scan_sum", "softplus(a+b)*c", "row.f32 vec.f32 vec.f32", "row.f32")
b("cumsum_g", "kda_prefill", 'cumsum_g(g_raw, rows) -> "g_cum"', "g_raw 在片上，普通行格式 float16", "沿 token 方向对 g 求前缀和。累加用 float32，结果是普通行格式 float32。", "scan_sum", "a", "row.f16", "row.f32")
b("pack_state", "kda_prefill", 'pack_state(state) -> "state_tiles"', "state 在片上，普通行格式 float32", "把状态矩阵转成 float16，转置后排成 tile，下一步作为矩阵乘的右矩阵。", "map", "a", "row.f32", "tile.f16", "rhs_t")
b("diag_inverse", "kda_prefill", 'diag_inverse(L) -> "Linv"', "L 在片上，32×32 下三角矩阵，普通行格式 float32", "求这个下三角矩阵的逆，用 float32 前向代入，结果仍是普通行格式 float32。", "tri_inverse", "a", "row.f32", "row.f32")
b("update_state", "mamba2_prefill", 'update_state(state, decay, delta) -> "new_state"', "state 在片上，普通行格式 float32；decay 每行一个 float32；delta 在片上，tile 格式 float16", "用这一段的增量更新状态：旧状态每行乘以该行的衰减系数，再加上 delta，结果是普通行格式 float32。", "map", "a*b+c", "row.f32 vec.f32 tile.f16", "row.f32")
b("norm_out", "fa_decode", 'norm_out(acc, sums) -> "output"', "acc 在片上，tile 格式 float16；sums 每行一个 float32；output 在 DDR", "每行除以该行的指数和，得到最终结果，转成 float32，按普通行格式直接写进 DDR。", "map", "a/b", "tile.f16 vec.f32", "row.f32@ddr")
b("pack_q", "dsa_indexer", 'pack_q(q_raw, rows) -> "q_tiles"', "q_raw 在片上，普通行格式 float16", "把 q 按原来的行序排成 tile，作为矩阵乘的左矩阵。", "map", "a", "row.f16", "tile.f16", "lhs", trap="layout_q")
b("softmax_nomask", "trap", 'softmax_nomask(scores, maxima, sums, q_rows, kv_rows) -> "probs, rescale, maxima, sums"', "scores 在片上，tile 格式 float16", "分数按列分段到来，没有 mask。每行保存到目前为止的最大值 maxima 和指数和 sums（float32）。对这一段：更新每行最大值，分数减去它再取指数得到 probs（tile 格式 float16），旧的和按最大值的变化缩放后加上新的和；每行的缩放系数写成只存对角 tile 的 float16 对角阵 rescale。", "softmax_online", "a", "tile.f16 vec.f32 vec.f32", "tile.f16 diag.f16 vec.f32 vec.f32", trap="softmax")
b("softmax_whole", "trap", 'softmax_whole(scores, mask) -> "probs"', "scores 在片上，tile 格式 float16；mask 在片上，普通行格式 float16", "每一行的分数已经全部到齐。加上 mask 后直接对整行做 softmax，得到归一化的概率，tile 格式 float16。", "softmax", "a+b", "tile.f16 row.f16", "tile.f16", trap="softmax")
b("unpack_half", "trap", 'unpack_half(tiles, rows) -> "rows_out"', "tiles 在片上，tile 格式 float16", "把 tile 格式的矩阵结果还原成普通行格式，类型仍是 float16，行序不变，放在片上。", "map", "a", "tile.f16", "row.f16", trap="convert_out")
b("decay_products", "trap", 'decay_products(g_raw, rows) -> "g_prod"', "g_raw 在片上，普通行格式 float16", "沿 token 方向对 g 求前缀积：第 t 个输出是前 t 个 token 的 g 相乘。结果是普通行格式 float32。", "scan_prod", "a", "row.f16", "row.f32", trap="cumsum_g")
b("diff_out", "trap", 'diff_out(x, y, rows) -> "out_rows"', "x、y 在片上，都是 tile 格式 float16", "逐元素算 x 减 y，再乘上同一个缩放常数，存成片上的普通行格式 float32。", "map", "(a-b)*s", "tile.f16 tile.f16", "row.f32", trap="combine_out")
b("write_result", "kda_prefill", 'write_result(o_tiles, rows) -> "o"', "o_tiles 在片上，tile 格式 float16；o 在 DDR", "把矩阵引擎算出的结果展开成普通的行，转成 float32，线程直接写进 DDR 里的输出。", "map", "a", "tile.f16", "row.f32@ddr", same="store_y")
b("row_energy", "trap", 'row_energy(x, rows) -> "energy"', "x 在片上，普通行格式 float16", "算每一行元素的平方和，每行得到一个 float32。", "reduce_sum", "a*a", "row.f16", "vec.f32")
random.Random(7).shuffle(B)
for i, x in enumerate(B): x["id"] = f"B{i + 1:02d}"
A.joinpath("runs/blocks-orig.json").write_text(json.dumps([{k: x[k] for k in ("id", "signature", "data", "prompt")} for x in B], ensure_ascii=False, indent=1))
for x in B: x["address"] = address({**x["ref"], "id": x["id"]})
by = {}
for x in B: by.setdefault(x["address"], []).append(x["name"])
print(len(B), "blocks", len(by), "addresses; shared:", [v for v in by.values() if len(v) > 1])
H.joinpath("reference.json").write_text(json.dumps(B, ensure_ascii=False, indent=1))
