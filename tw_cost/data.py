"""Load measured FA prefill points (copy of the sweep CSVs under results/stage4-cost-model/data)."""
import csv, hashlib
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "results" / "stage4-cost-model" / "data"
SRC_DIR = "hexagon-build/results/dev-fa-tile-tuning-20261208"

def load_measured(include_failed=False):
    rows = []
    for r in csv.DictReader((DATA / "search-grid.csv").open()):
        if not r["ours_us"]: continue
        if r["fp64"] != "PASS" and not include_failed: continue
        rows.append(dict(key=r["shape_key"], S=int(r["S"]), H=int(r["H"]), KVH=int(r["KVH"]), BR=int(r["BR"]), BC=int(r["BC"]),
                         us=float(r["ours_us"]), vtcm=int(r["vtcm_bytes"])))
    return rows

def load_legal_csv():
    out = []
    for r in csv.DictReader((DATA / "legal-set.csv").open()):
        out.append(dict(key=r["shape_key"], S=int(r["S"]), H=int(r["H"]), KVH=int(r["KVH"]), BR=int(r["BR"]), BC=int(r["BC"]),
                        legal=r["legal"] == "1", vtcm=int(r["vtcm_bytes"]) if r["vtcm_bytes"] else None, reject=r["reject"]))
    return out

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
