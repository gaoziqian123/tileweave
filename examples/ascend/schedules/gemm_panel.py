ROUTES = dict(load='gm_to_l1', move='l1_to_l0', mma='mma', fix='l0c_to_gm')
BUFFERS = dict(l1=(('a','b'), {'L1':49152}, 2),
               l0=(('left','right'), {'L0A':16384,'L0B':32768}, 2),
               accumulator=(('acc',), {'L0C':131072}, 1))
FIXED_SLOTS = False
MAX_LAG = 2
