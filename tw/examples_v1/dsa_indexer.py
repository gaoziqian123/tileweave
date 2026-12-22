"""DSA indexer prefill, record style.  The streaming protocol (claims, counters, rings, cancellation) lives in the
two workers, which are kept verbatim as raw fragments; the entry declares the buffers and starts the two sides."""
from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()
AT = H.layout.tile32(zip=2, tile_order="row")
WT = H.layout.tile32(zip=2, tile_order="column")
K_NEXT = 0
K_DONE = 1
Q_NEXT = 2
O_NEXT = 3
HMX_DONE = 4
O_COUNT = 5
ABORT = 6
K_CHUNK = 2


@TW.block(reads=("ktiles", "qring", "wring", "scales"), writes=("xs", "oring"), engine="hmx_thread",
          protocol=("ktiles", "qring", "wring", "oring"))
def job_hmx(tid, nworkers, b, st, tokens, keys, heads, qr, o_ring, group):
    nct = keys // 32
    gcols = group * 32
    nfull = keys // gcols
    tail = keys - nfull * gcols
    live = 1
    waiting = 1
    while waiting == 1:
        if H.atomic_load(st.ctl[K_DONE]) >= nct:
            waiting = 0
        elif H.atomic_load(st.ctl[ABORT]) != 0:
            waiting = 0
            live = 0
        else:
            H.pause()
    for t in H.serial(tokens):
        qs = t % qr
        os = t % o_ring
        if live == 1:
            waiting = 1
            while waiting == 1:
                if H.atomic_load(st.qready[qs]) == t + 1:
                    waiting = 0
                elif H.atomic_load(st.ctl[ABORT]) != 0:
                    waiting = 0
                    live = 0
                else:
                    H.pause()
        if live == 1 and t >= o_ring:
            waiting = 1
            while waiting == 1:
                if H.atomic_load(st.ofree[os]) == t - o_ring + 1:
                    waiting = 0
                elif H.atomic_load(st.ctl[ABORT]) != 0:
                    waiting = 0
                    live = 0
                else:
                    H.pause()
        if live == 1:
            with H.hmx_sequence():
                for g in H.serial(nfull):
                    H.hmx_product(dst=b.xs[:, 0:gcols], lhs=b.qring[qs], rhs=b.ktiles[:, g * gcols:g * gcols + gcols],
                                  scales=b.scales[0:128], store="relu")
                    H.hmx_product(dst=b.oring[os, :, g * gcols:g * gcols + gcols], lhs=b.wring[qs],
                                  rhs=b.xs[:, 0:gcols], scales=b.scales[0:128])
                if tail > 0:
                    H.hmx_product(dst=b.xs[:, 0:tail], lhs=b.qring[qs], rhs=b.ktiles[:, nfull * gcols:keys],
                                  scales=b.scales[0:128], store="relu")
                    H.hmx_product(dst=b.oring[os, :, nfull * gcols:keys], lhs=b.wring[qs],
                                  rhs=b.xs[:, 0:tail], scales=b.scales[0:128])
            H.atomic_store(st.ctl[HMX_DONE], t + 1)


@TW.block(reads=("oring",), writes=("ktiles", "qring", "wring"), protocol=("ktiles", "qring", "wring", "oring"))
def job_hvx(tid, nworkers, b, st, q, k, w, mask, res, tokens, keys, heads, dim, qr, o_ring):
    nct = keys // 32
    # ---- k tile columns, claimed in chunks ---------------------------------
    if tid * K_CHUNK < nct:
        H.l2fetch(k[tid * K_CHUNK * 32:H.min(tid * K_CHUNK + K_CHUNK, nct) * 32, :])
    more = 1
    while more == 1:
        c0 = H.atomic_fetch_add(st.ctl[K_NEXT], K_CHUNK)
        if c0 >= nct:
            more = 0
        else:
            c1 = H.min(c0 + K_CHUNK, nct)
            cn = c0 + nworkers * K_CHUNK      # the chunk this job will most likely claim next
            if cn < nct:
                H.l2fetch(k[cn * 32:H.min(cn + K_CHUNK, nct) * 32, :])
            for c in H.serial(c0, c1):
                H.convert_layout(k[c * 32:c * 32 + 32, :].transpose(1, 0), b.ktiles[:, c * 32:c * 32 + 32])
            H.atomic_fetch_add(st.ctl[K_DONE], c1 - c0)
    # ---- tokens: output stage first, then q/w packing, else spin ------------
    run = 1
    while run == 1:
        if H.atomic_load(st.ctl[O_COUNT]) >= tokens:
            run = 0
        elif H.atomic_load(st.ctl[ABORT]) != 0:
            run = 0
        else:
            did = 0
            to = H.atomic_load(st.ctl[O_NEXT])
            if to < H.atomic_load(st.ctl[HMX_DONE]):
                did = 1
                if H.atomic_cas(st.ctl[O_NEXT], to, to + 1) == 1:
                    os = to % o_ring
                    if to + 1 < tokens:
                        H.l2fetch(mask[to + 1, :])
                    H.widen_add(dst=res[to, :], src=b.oring[os, 0, :], addend=mask[to, :])
                    H.atomic_store(st.ofree[os], to + 1)
                    H.atomic_fetch_add(st.ctl[O_COUNT], 1)
            if did == 0:
                tq = H.atomic_load(st.ctl[Q_NEXT])
                if tq < tokens and tq < H.atomic_load(st.ctl[HMX_DONE]) + qr:
                    did = 1
                    if H.atomic_cas(st.ctl[Q_NEXT], tq, tq + 1) == 1:
                        qs = tq % qr
                        if tq + 1 < tokens:
                            H.l2fetch(q[tq + 1])
                        for r in H.serial(heads // 32):
                            H.convert_layout(q[tq, r * 32:r * 32 + 32, :], b.qring[qs, r * 32:r * 32 + 32, :])
                        # row 0 of the w activation tiles (rows 1..31 stay zero)
                        zero = H.broadcast(0.0, shape=(64,), dtype="float16")
                        for e in H.serial(0, heads, 32):
                            H.zip_store(b.wring[qs, 0:2, e:e + 32], H.load_vector(w[tq, e:e + 32]), zero)
                        H.atomic_store(st.qready[qs], tq + 1)
            if did == 0:
                H.pause()


@TW.fragment(writes=("scales", "wring"))
def setup(b, st):
    H.fill(st.ctl, 0)
    H.fill(st.qready, 0)
    H.fill(st.ofree, 0)
    H.hmx_scales(b.scales[0:128], 1.0)       # unit column scales, bias 0
    H.fill(b.wring, 0.0)


@TW.kernel
def dsa_indexer_prefill(q: H.Tensor, k: H.Tensor, w: H.Tensor, mask: H.Tensor, res: H.Tensor, workers: int,
                        tokens=960, keys=4096, heads=64, dim=128, qr=8, o_ring=26, group=32):
    b = TW.record(
        scales=TW.buf("float16", ROW, (1024,)),
        ktiles=TW.buf("float16", WT, (dim, keys)),
        qring=TW.buf("float16", AT, (qr, heads, dim)),
        wring=TW.buf("float16", AT, (qr, 32, heads)),
        xs=TW.buf("float16", WT, (heads, group * 32)),
        oring=TW.buf("float16", AT, (o_ring, 32, keys)))
    st = TW.record(ctl=TW.buf("int32", ROW, (8,), storage="ddr"), qready=TW.buf("int32", ROW, (qr,), storage="ddr"),
                   ofree=TW.buf("int32", ROW, (o_ring,), storage="ddr"))
    setup(b, st)
    job_hmx(b, st, tokens, keys, heads, qr, o_ring, group, cancel=st.ctl[ABORT])
    job_hvx(b, st, q, k, w, mask, res, tokens, keys, heads, dim, qr, o_ring, threads=workers)
