"""Compile one H kernel file on the host with explicit tensor specs (kernels the shared case builder does not know).
usage: python -m tw.compile_file KERNEL.py ENTRY CASE.json OUT     CASE.json = {"specs": {...}, "params": {...}}"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main(path, entry, case, out):
    case = json.loads(Path(case).read_text())
    spec = importlib.util.spec_from_file_location(f"tw_file_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = getattr(module, entry)
    accepted = kernel.signature.parameters
    kernel.compile(output_dir=out, tensor_specs=case["specs"], **{k: v for k, v in case["params"].items() if k in accepted})
    print(hashlib.sha256((Path(out) / "generated.c").read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:5])
