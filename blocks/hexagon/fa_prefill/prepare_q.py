@H.worker
def prepare_q(tid, nworkers, raw, packed, q_rows):
    # 将[4个GQA head, token, D]按逻辑[token, 4个head, D]读取，再打包。
    for row in H.serial(tid * 2, q_rows * 4, nworkers * 2):
        token, head = row // 4, row % 4
        H.convert_layout(raw[head:head + 2, token, :], packed[row:row + 2, :], layout=Q32)
