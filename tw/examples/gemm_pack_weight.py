"""GEMM weight packing: row-major W -> Wp in the B32 tile layout, serial semantics."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()
B32 = H.layout.tile32(zip=2, tile_order="row", inner_transpose=True)


@TW.block(out={"packed": TW.buf("float16", B32, shape=lambda raw: raw.shape)},
          work=lambda cols, K: (cols // 32) * (K // 32))
def prepare_weight(tid, nworkers, raw, packed, cols, K):
    count = H.ceildiv((cols // 32) * (K // 32), nworkers)
    first = H.min(tid * count, (cols // 32) * (K // 32))
    last = H.min((tid + 1) * count, (cols // 32) * (K // 32))
    H.convert_layout(src=raw, dst=packed, layout=B32,
                     tiles=H.region(first, last - first), packing="scatter_f16_tiles")


@TW.kernel
def gemm_pack_weight(W: H.Tensor, Wp: H.Tensor, N=4096, K=4096):
    for chunk in TW.tiles(N, exact=True):
        raw = TW.fetch(W[chunk, :K])
        packed = prepare_weight(raw, chunk.size, K)
        TW.store(Wp[chunk, :K], packed, flags=1)
