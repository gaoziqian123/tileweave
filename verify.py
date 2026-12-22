"""Check that extraction followed by composition preserves the source."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from weave import ROOT, render, validate_family, family_recipe


recipes = sorted((ROOT / "recipes").glob("*.json"))
if {p.stem for p in recipes} != {"gemm_prefill", "gemm_decode", "fa_prefill", "fa_decode", "gdn_prefill", "gdn_decode", "opencl_fa_prefill", "opencl_gemm_prefill", "opencl_gemm_decode", "opencl_fa_decode", "opencl_fa_decode_reduce"}:
    raise SystemExit("Expected six Hexagon recipes plus five validated MNN source recipes")
for recipe_path in recipes:
    recipe = json.loads(recipe_path.read_text())
    original = (ROOT.parent / recipe["source"]).read_bytes()
    if hashlib.sha256(original).hexdigest() != recipe["source_sha256"]:
        raise SystemExit(f"{recipe['name']}: original DSL changed; review extraction")
    generated = render(recipe_path).encode()
    if generated != original:
        raise SystemExit(f"FAIL: {recipe['name']} differs from original")
    for name, digest in recipe.get("support_sha256", {}).items():
        data = (ROOT / "support/opencl" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        assert data == (ROOT.parent / "gpu/mnn-fa" / name).read_bytes()
    print(f"PASS: {recipe['name']}: byte-identical; {len(recipe['bindings'])} blocks")

manifest = validate_family(ROOT / "families/fa_prefill.json")
for family in ("gemm_prefill", "gemm_decode", "fa_decode"):
    validate_family(ROOT / f"families/{family}.json")
for backend in manifest["backends"]:
    assert render(family_recipe("fa_prefill", backend))
try:
    family_recipe("fa_prefill", "cuda")
except ValueError:
    print("PASS: unsupported backend rejected")
else:
    raise AssertionError("Unsupported backend accepted")
print("PASS: shared FA stages cover every backend block exactly once (not a schedule)")
result = subprocess.run([sys.executable, str(ROOT / "weave.py"), "render",
                         "--family", "fa_prefill", "--backend", "cuda"],
                        capture_output=True, text=True)
assert result.returncode == 2 and "Unsupported backend" in result.stderr
print("PASS: CLI rejects unsupported backend with exit 2")

# Source-only artifact preflight; never masquerade as a compiler_run package.
evidence = ROOT / "results/source-preflight"
evidence.mkdir(parents=True, exist_ok=True)
parameters = {"family": "fa_prefill", "backends": list(manifest["backends"]),
              "scope": "source reconstruction only", "device_rerun": False,
              "reference": "gpu/mnn-fa/REPORT.md", "seed": 1234,
              "dtype": "FP16 storage / FP32 OpenCL compute"}
status = {"status": "PASS", "artifact_class": "SINGLE_ENTRY_ARTIFACT",
          "artifact_kind": "OpenCL source only; NOT compiler_run compatible",
           "source_reconstruction_count": len(recipes), "stage_bindings": "PASS",
          "abi": "unchanged source signature; no binary ABI test",
          "workspace_vs_compiler_run": "N/A: OpenCL source, no Hexagon runner artifact",
          "sdk_returncode": None, "sdk_status": "NOT_RUN_SOURCE_ONLY",
          "compiler_run_preflight": "BLOCKED_NOT_A_COMPILER_RUN_PACKAGE"}
for name, value in (("generation-parameters.json", parameters),
                    ("generation-status.json", status)):
    (evidence / name).write_text(json.dumps(value, indent=2) + "\n")
hashes = []
for path in recipes:
    recipe = json.loads(path.read_text())
    source_hash = hashlib.sha256(render(path).encode()).hexdigest()
    hashes.append(f"{source_hash}  {recipe['name']}\n")
(evidence / "source-sha256").write_text("".join(hashes))
(evidence / "artifact-sha256").write_text("".join(hashes))
