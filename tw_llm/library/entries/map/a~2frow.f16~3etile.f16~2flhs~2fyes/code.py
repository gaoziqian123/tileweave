@H.worker
def prepare_q(tid, nworkers, raw, packed, q_rows, layout, gqa):
    q_rows = H.scalar_cast(q_rows, "int32")
    half = gqa // 2
    # 一份工作是目标里的一对行：同一个 token 的第 2i、2i+1 个 head。
    for p in H.serial(tid, q_rows * half, nworkers):
        t = p // half
        i = p % half
        H.convert_layout(
            raw[i * 2:i * 2 + 2, t, 0:128],
            packed[p * 2:p * 2 + 2, 0:128],
            layout=layout,
        )
