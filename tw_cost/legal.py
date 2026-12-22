"""Legal tunable values: layout multiples, on-chip total <= limit, kernel-specific extras (from the description + FA_EXTRA)."""
from .features import onchip_bytes

# Candidate grid used by the measured sweep (hexagon-build/results/dev-fa-tile-tuning-20261208/scripts/make_legal_matrix.py)
GRID = dict(BR=[32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 480, 512, 640, 768, 960, 1024],
            BC=[64, 96, 128, 160, 192, 256, 320, 384, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024])

def legal(desc, shape, tiles, extra=None):
    """-> (ok, reason). Rules: tile sizes multiple of 32 (layout), 0 < tile <= S (a block larger than the sequence is
    never useful and the sweep excluded it), on-chip bytes (planes + runtime extra) <= limit.
    `extra` : optional list of callables (shape, tiles) -> reason or None  (kernel-specific known conditions)."""
    mult = desc.get("tile_multiples", {})
    for k, v in tiles.items():
        m = mult.get(k, 32)
        if v % m: return False, f"{k}={v} not a multiple of {m} (kernel-declared)"
        if v % 32: return False, f"{k}={v} not a multiple of 32"
        if v <= 0 or v > shape["S"]: return False, f"{k}={v} outside (0, S]"
    ob = onchip_bytes(desc, shape, tiles)
    if ob > desc["onchip_bytes_limit"]: return False, f"on-chip {ob} > {desc['onchip_bytes_limit']}"
    for fn in (extra or []):
        r = fn(shape, tiles)
        if r: return False, r
    return True, ""

def enumerate_legal(desc, shape, grid=GRID, extra=None):
    out = []
    for br in grid["BR"]:
        for bc in grid["BC"]:
            t = dict(BR=br, BC=bc); ok, why = legal(desc, shape, t, extra)
            out.append((t, ok, why))
    return out

# Known fa_prefill extra conditions. The compiler does not check them (plan 12.3): they are the generator's job.
def fa_extra(shape, tiles):
    # BC: K/V planes are consumed in 32-column HMX tiles and softmax walks 64-column chunks with a tail path; measured BC
    # values include 96/160/... so BC % 64 is NOT required (sweep ran BC=96 PASS).  Q rows per block r = G*BR: the
    # query-plane padding aligns to 32 so any BR % 32 == 0 works.
    return None
