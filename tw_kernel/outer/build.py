"""HexTile -> C for one kernel written by generate.py.   usage (venv and PYTHONPATH of tilelang): python build.py <kernel.py> <new output dir>"""
import importlib.util
import json
import sys
from pathlib import Path


def build(kernel, out):
    """Same checks as for the hand-written kernels: on-chip bytes <= 8 MiB, no lowering rule switched off."""
    meta = json.loads(Path(kernel).with_suffix(".json").read_text())
    spec = importlib.util.spec_from_file_location("outer_" + Path(kernel).resolve().parent.name.replace("-", "_"), kernel)
    mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    getattr(mod, meta["entry"]).compile(output_dir=Path(out), tensor_specs=meta["tensor_specs"])
    man = json.loads((Path(out) / "lowering-manifest.json").read_text())
    assert not man["lowering"]["disabled"], "lowering rules switched off"
    ws = man["workspace"][meta["entry"]]["conservative_workspace_bytes"]
    if ws["vtcm"] > 8 << 20:
        sys.exit(f"片上内存超了：{ws}")
    return ws


if __name__ == "__main__":
    print("OK", build(*sys.argv[1:3]))
