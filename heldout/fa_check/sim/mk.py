"""Writes sim inputs / checks sim outputs for harness.c (dev-fa-realinput-20261210 diagnostic)."""
import sys, numpy as np
def tile_index(r, c, BC):  # zip2 row-tile layout used by S32 (element units)
    return ((r // 32) * (BC // 32) + c // 32) * 1024 + ((r % 32) // 2) * 64 + (c % 32) * 2 + (r % 2)
def pack(A, BC):
    R, C = A.shape; out = np.zeros(R * BC, np.float16)
    r, c = np.meshgrid(np.arange(R), np.arange(C), indexing='ij'); out[tile_index(r, c, BC)] = A; return out
def unpack(buf, R, BC):
    r, c = np.meshgrid(np.arange(R), np.arange(BC), indexing='ij'); return buf[tile_index(r, c, BC)]
def make(path, rows, kv, BC, BR, maskkind, seed=7, ralloc=None):
    ralloc = ralloc or rows
    rng = np.random.default_rng(seed)
    s = np.zeros((ralloc, BC), np.float16)
    s[:rows, :kv] = (rng.standard_normal((rows, kv)) * 1.44).astype(np.float16)
    s[:rows, kv:] = (rng.standard_normal((rows, BC - kv)) * 30).astype(np.float16)  # stale garbage beyond kv
    mask = np.zeros((4, BR, BC), np.float16)
    if maskkind == 'causal':
        t = np.arange(BR)[:, None]; j = np.arange(BC)[None, :]
        mask[0] = np.where(j <= t + (kv - BR if kv > BR else 0), 0, -np.inf).astype(np.float16)
    mx = (ralloc + 63) // 64 * 64
    with open(path, 'wb') as f:
        np.array([rows, kv, BC, BR, 6, ralloc], np.int32).tofile(f)
        pack(s, BC).tofile(f); mask.tofile(f)
        np.full(mx, -10000, np.float32).tofile(f); np.zeros(mx, np.float32).tofile(f)
    np.savez(path + '.npz', s=s, mask=mask[0])
def check(inp, out, rows, kv, BC, ralloc=None):
    ralloc = ralloc or rows
    d = np.load(inp + '.npz'); s = d['s'].astype(np.float32); mask = d['mask'].astype(np.float32)
    mx = (ralloc + 63) // 64 * 64
    raw = np.fromfile(out, np.uint8)
    P = unpack(raw[:ralloc * BC * 2].view(np.float16), ralloc, BC).astype(np.float64)
    MA = raw[ralloc * BC * 2: ralloc * BC * 2 + mx * 4].view(np.float32)
    SU = raw[ralloc * BC * 2 + mx * 4: ralloc * BC * 2 + 2 * mx * 4].view(np.float32)
    log2e = np.float32(np.float16(1.4426950408889634))
    a = s[:rows, :kv] + mask[np.arange(rows)[:, None] // 4, np.arange(kv)[None, :]] * log2e
    a = np.where(mask[np.arange(rows)[:, None] // 4, np.arange(kv)[None, :]] > -16, a, -65504)
    m = np.maximum(a.max(1), -10000)
    ref = np.exp2(a - m[:, None])
    got = P[:rows, :kv]
    err = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-3)
    bad = err > 0.02
    print(f'rows={rows} kv={kv}: max|m err|={np.abs(MA[:rows]-m).max():.3g} sums rel err max={np.abs(SU[:rows]-ref.sum(1)).max()/ref.sum(1).min():.3g} '
          f'P bad={bad.sum()}/{bad.size} max_rel={err.max():.3g} tail P nonzero beyond kv={np.count_nonzero(P[:rows, kv:])}')
    if bad.any():
        rr, cc = np.nonzero(bad); print(' first bad', list(zip(rr[:12].tolist(), cc[:12].tolist())))
        print(' bad by row%%64 (first 8):', np.bincount(rr % 64, minlength=64)[:8], ' rows with bad', len(set(rr.tolist())), ' cols by 64-chunk', np.bincount(cc // 64))
if __name__ == '__main__':
    if sys.argv[1] == 'make': make(sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7])
    else: check(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:7]))
