"""One GQA head group. Each shard covers a contiguous range of KV panels."""
@kernel
def fa_decode(Q, K, V, Y):
    for part in steps(PARTS, 1):
        for i in steps(SHARD, BN):
            scores = qk(Q, K[part,i])
            probs, m, z, scale = softmax(scores, prev(m))
            partial = pv(probs, V[part,i])
            o, l = merge(partial, z, scale, prev(o), prev(l))
        packet = publish(o, l, m)
    Y = combine(packet)


@matrix
def qk(Q, K):
    scores = fp16(Q @ transpose(K))


@block
def softmax(scores, m):
    x = fp32(scores) * 128 ** (-0.5)
    new = max(m, max_j(x))
    probs = exp(x - new)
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


@transfer
def publish(o, l, m):
    packet = pack(o, l, -m)


@block
def combine(packet):
    coef = exp(min_part(packet.neg_m) - packet.neg_m)
    Y = fp16(sum_part(coef * packet.o) / sum_part(coef * packet.l))
