"""Canonical JSON form of the tables that the solvers and the generator read (golden files of tests/test_examples.py)."""
import dataclasses
import math


def canon(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"__" + type(x).__name__: [[f.name, canon(getattr(x, f.name))] for f in dataclasses.fields(x)]}
    if isinstance(x, dict):
        return {"__dict": [[canon(k), canon(v)] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {"__tuple": [canon(v) for v in x]}
    if isinstance(x, list):
        return [canon(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return {"__set": sorted(canon(v) for v in x)}
    if isinstance(x, float) and not math.isfinite(x):
        return {"__float": repr(x)}
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError(type(x).__name__)


def problem(d):
    """a problem dict: the order of its top-level keys does not matter (the order of its tensors does)"""
    return sorted([k, canon(v)] for k, v in d.items())


def constants(m, skip=()):
    """every upper-case module constant that is plain data"""
    out = {}
    ns = m if isinstance(m, dict) else vars(m)
    for k in sorted(ns):
        if not k.isupper() or k.startswith("_") or k in skip:
            continue
        try:
            out[k] = canon(ns[k])
        except TypeError:
            continue
    return out


def evaluated(ns, shapes, names, plan_of):
    """callables of a cost model evaluated on every shape with a plan (the core plan)"""
    out = []
    for s in shapes:
        p = plan_of(s)
        row = {"shape": canon(s), "plan": canon(p)}
        for n in names:
            if n in ns:
                row[n] = canon(ns[n](s, p))
        out.append(row)
    return out


def decode(x):
    """the inverse of canon() for the types it writes (dataclasses by name from `types`)"""
    return _decode(x, {})


def _decode(x, types):
    if isinstance(x, list):
        return [_decode(v, types) for v in x]
    if isinstance(x, dict):
        (k, v), = x.items()
        if k == "__dict":
            return {_decode(a, types): _decode(b, types) for a, b in v}
        if k == "__tuple":
            return tuple(_decode(a, types) for a in v)
        if k == "__set":
            return set(_decode(a, types) for a in v)
        if k == "__float":
            return float(v)
        return (k[2:], {a: _decode(b, types) for a, b in v})
    return x
