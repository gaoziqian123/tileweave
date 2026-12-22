"""GDN decode (one token per step, state 128 x 128 float32 per value head) as a ring serial program (batch B, 2026-12-21).
Serial meaning, per worker w (value heads hv = w, w + 6, ...; item = one value head):
    S = fetch(S0[hv]);  for t in tokens: (q, k, v copies, gates) -> gdd_dot, gdd_proj, gdd_out, gdd_update (derived blocks);  S1[hv] = store(S)
The stored buffer is the fetched slot (state updated in place): STORE_FROM_FETCH.
Prices (estimates, not measured): per token 0.6 µs for the three small FP16 -> FP32 input copies and the scalar gate (synchronous copies), and
0.02 µs per KiB of the float32 state for the vector work (k^T S and q^T S read S once, the update reads and writes it once); fetch / store 64 KiB."""
import math
SHAPES = [dict(T=1, HK=16, HV=32), dict(T=1, HK=8, HV=16), dict(T=1, HK=32, HV=64)]        # GDND0..GDND2 of the core row
WORKERS = 6
DEPTHS = (1, 2, 3)
PARAMS = {}
STORE_FROM_FETCH = True
CALL, DISPATCH = 2.152824569816757, 0.30339265738558435
ITEMS = lambda s, p: math.ceil(s["HV"] / WORKERS)
STREAMS = lambda s, p: min(WORKERS, s["HV"])
FETCH_KIB = lambda s, p: 64.0
STORE_KIB = lambda s, p: 64.0 + s["T"] * 128 * 2 / 1024
COMPUTE_US = lambda s, p: s["T"] * (0.6 + 0.02 * 64)
FIXED_US = lambda s, p: CALL + DISPATCH
ONCHIP = lambda s, p: 2 * 1024 * 1024 + min(WORKERS, s["HV"]) * p["depth"] * 128 * 128 * 4
CORE = lambda s: dict(depth=1, lead=0, store="sync")          # tilelang/examples/hexagon/gdn_decode/kernel.py: H.copy in, compute, H.copy out


# ---- code of a plan: the derived kernel (dev-derive-allops2-20261221 gdn_decode/kernel/kernel.py) with its head loop made from the plan ----
HEAD = '''    nh = H.ceildiv(v_heads - tid, nworkers)
    rd = H.alloc_ticket_array({D}, engine="dma")
    sd = H.alloc_ticket_array({D}, engine="dma")
    for i in H.serial(0, H.min({L}, nh)):
        rd[i % {D}] = H.dma_submit(dst=state[tid, i % {D}], src=S0[tid + i * nworkers])
    for i in H.serial(nh):
        slot = i % {D}
        hv = tid + i * nworkers
        S = state[tid, slot]
        hk = hv % k_heads
        H.wait_dma(rd[slot])
'''
TAIL = '''        if i + {L} < nh:
            j = i + {L}
            if j >= {D}:
                H.wait_dma(sd[j % {D}])
            rd[j % {D}] = H.dma_submit(dst=state[tid, j % {D}], src=S0[tid + j * nworkers])
        sd[slot] = H.dma_submit(dst=S1[hv], src=state[tid, slot])
    for i in H.serial(H.max(0, nh - {D}), nh):
        H.wait_dma(sd[i % {D}])
'''


def kernel(derived_kernel_text, plan):
    D, L = plan["depth"], plan["lead"]
    assert plan["store"] == "async" and 1 <= L <= D, "this code form: async stores, a prefetch lead of 1..D"
    t = derived_kernel_text
    lines = t.split("\n")
    a = lines.index("    for hv in H.serial(tid, v_heads, nworkers):")
    assert lines[a + 1] == "        hk = hv % k_heads" and lines[a + 2] == "        H.copy(dst=S, src=S0[hv])"
    b = next(i for i in range(a, len(lines)) if lines[i] == "        H.copy(dst=S1[hv], src=S)")
    s0 = [i for i in range(a) if lines[i].strip() == "S = state[tid]"]
    assert len(s0) == 1
    body = lines[a + 3:b]                                   # the token loop, unchanged
    fill = lambda x: x.replace("{D}", str(D)).replace("{L}", str(L))
    new = lines[:s0[0]] + lines[s0[0] + 1:a] + fill(HEAD).rstrip("\n").split("\n") + body + fill(TAIL).rstrip("\n").split("\n") + lines[b + 1:]
    t = "\n".join(new)
    old = "state = H.alloc_vtcm((H.min(workers, v_heads), 128, 128), \"float32\")"
    assert t.count(old) == 1
    return t.replace(old, f"state = H.alloc_vtcm((H.min(workers, v_heads), {D}, 128, 128), \"float32\")")
