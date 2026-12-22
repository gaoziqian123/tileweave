"""Score the answers.  usage: python score.py <dir with w*/answer.json>"""
import itertools, json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "address")); from address import address
ref = {x["id"]: x for x in json.loads((H / "reference.json").read_text())}
out, total, hits, false, bad = {}, 0, 0, [], []
for f in sorted(Path(sys.argv[1]).glob("w*/answer.json")):
    w, got = f.parent.name, {r["id"]: r for r in json.loads(f.read_text())}; out[w] = {}; n = 0
    for i, x in ref.items():
        total += 1
        try: a = address(got[i])
        except Exception as e: a = None; bad.append((w, i, str(e)))
        out[w][i] = a
        if a == x["address"]: n += 1; continue
        other = [y["name"] for y in ref.values() if y["address"] == a]
        if other: false.append((w, x["name"], other))
        wrong = {k: got.get(i, {}).get(k) for k in x["ref"] if got.get(i, {}).get(k) != x["ref"][k]}
        print(f"{w} {i} {x['name']}: {a}\n     want {x['address']}   differs: {wrong}")
    hits += n; print(f"== {w}: {n}/{len(ref)}")
print(f"hit rate {hits}/{total} = {hits / total:.3f}; false hits {len(false)} {false}; invalid {bad}")
for a, b in itertools.combinations(out, 2): print(a, b, "same address", sum(out[a][i] is not None and out[a][i] == out[b][i] for i in ref), "/", len(ref))
