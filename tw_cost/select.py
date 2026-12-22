"""Rank legal candidates by a model, return the first k.  `score` : callable list-of-tiles -> predicted time (lower better)."""
def top_k(candidates, score, k=3):
    pred = score(candidates)
    order = sorted(range(len(candidates)), key=lambda i: (pred[i], -candidates[i]["BR"] * candidates[i]["BC"]))
    return [(candidates[i], float(pred[i])) for i in order[:k]]
