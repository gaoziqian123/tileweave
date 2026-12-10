"""Compare the generator's capacity model with the compiler's bound for each result directory.
usage: python3 -m tw.capacity_check RESULT_DIR [...]   (RESULT_DIR holds storage.json and c/lowering-manifest.json)"""
import json
import sys
from pathlib import Path


def main(dirs):
    bad = 0
    for d in map(Path, dirs):
        storage = json.loads((d / "storage.json").read_text())
        manifest = json.loads((d / "c/lowering-manifest.json").read_text())
        entry = [v for v in manifest["workspace"].values() if isinstance(v, dict) and v.get("workspace_allocations")]
        top = max(entry, key=lambda v: v["conservative_workspace_bytes"]["vtcm"]) if entry else None
        bound = top["conservative_workspace_bytes"] if top else dict(vtcm=0, ddr=0)
        own = top["own_workspace_upper_bound"] if top else dict(vtcm=0, ddr=0)       # DDR: the entry's own allocations; worker stacks are not modelled
        same = storage["vtcm_bytes"] == bound["vtcm"] and storage.get("ddr_bytes", own["ddr"]) == own["ddr"]
        bad += not same
        print(f"{d.name}: model {storage['vtcm_bytes']} compiler {bound['vtcm']} {'EQUAL' if same else 'DIFFERENT'}"
              + (f"; ddr (entry allocations) model {storage['ddr_bytes']} compiler {own['ddr']}" if "ddr_bytes" in storage else ""))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
