# Per-bank upper bounds for (BN,P)=(128,256) and (64,512).
# The adapter specializes byte counts for the actual TileLang gemm_v0 call.
ROUTES = dict(load='gm_to_l1', move='l1_to_l0', mma='mma', fix='l0c_to_gm')
BUFFERS = dict(l1=(('a','b'), {'L1':81920}, 2),
               l0=(('left','right'), {'L0A':16384,'L0B':65536}, 1),
               accumulator=(('acc',), {'L0C':8192}, 1))
FIXED_SLOTS = True
MAX_LAG = 1
