"""A query tile sees all prior KV tiles and the diagonal up to and including i."""
@kernel
def fa_causal(Q, K, V, Mask, Y):
    for i in steps(VISIBLE, 128):
        scores = qk(Q, K[i])
        probs, m, z, scale = softmax(scores, Mask[i], prev(m))
        partial = pv(probs, V[i])
        o, l = merge(partial, z, scale, prev(o), prev(l))
    Y = normalize(o, l)


@matrix
def qk(Q, K):
    scores = fp16(Q @ transpose(K))


@block
def softmax(scores, mask, m):
    x = fp32(scores) * 128 ** (-0.5)
    new = max(m, max_j(x))
    probs = mask * exp(x - new)
    z = sum_j(probs)
    scale = exp(m - new)
    probs = fp16(probs)
    m = new


@matrix
def pv(probs, V):
    partial = fp16(probs @ V)


@block
def merge(partial, z, scale, o, l):
    o = scale * o + fp32(partial)
    l = scale * l + z


@block
def normalize(o, l):
    Y = fp16(o / l)
