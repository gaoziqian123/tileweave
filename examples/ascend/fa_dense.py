"""Dense BHSD attention for one query tile. TileWeave reads this file as AST.

The first softmax initializes m from the tile, alpha=0. The first merge
initializes o and l, ignoring their previous values. GM packets are FP16.
"""


@kernel
def attention(Q, K, V):
    m, l, o = -1e30, 0, 0
    for t in steps(S, 512):
        scores = qk(Q, K[t])
        s = publish_scores(scores)
        m, alpha, z, probs = softmax(s, prev(m))
        p = publish_probs(probs)
        partial = pv(p, V[t])
        u = publish_partial(partial)
        l, o = merge(u, alpha, z, prev(l), prev(o))
    Y = normalize(o, l)


@matrix
def qk(Q, K):
    scores = mma_fp32(Q, K.T)


@transfer
def publish_scores(scores):
    s = gm_fp16(scores)


@block
def softmax(s, m):
    x = fp32(s) * (128 ** -0.5)
    new_m = max(m, max_j(x))
    alpha = exp(m - new_m)
    probs = exp(x - new_m)
    z = sum_j(probs)
    m = new_m


@transfer
def publish_probs(probs):
    p = gm_fp16(probs)


@matrix
def pv(p, V):
    partial = mma_fp32(p, V)


@transfer
def publish_partial(partial):
    u = gm_fp16(partial)


@block
def merge(u, alpha, z, l, o):
    l = alpha * l + z
    o = alpha * o + fp32(u)


@block
def normalize(o, l):
    Y = fp16(o / l)
