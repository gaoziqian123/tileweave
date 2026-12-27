"""Two query rows and one contiguous group of key panels, weights pre-scaled."""
@kernel
def dsa_indexer(Q, K, W, Mask, Out):
    for i in steps(Keys, 256):
        acc = score(Q, K[i])
        tile = fix(acc)
        scores = read(tile)
        Out = reduce_mask(scores, W, Mask[i])


@matrix
def score(Q, K):
    acc = Q @ transpose(K)


@transfer
def fix(acc):
    tile = fp16(relu(acc))


@transfer
def read(tile):
    scores = tile


@block
def reduce_mask(scores, W, Mask):
    Out = sum_h(fp32(scores) * fp32(W)) + fp32(Mask)
