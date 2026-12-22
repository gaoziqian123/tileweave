"""Extract six existing DSL kernels into source-preserving skeletons and blocks."""

import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
DSL = ROOT.parent / "tilelang/examples/hexagon"

# Inclusive source ranges. Hardware-specific ordering stays in each skeleton.
# Fragments intentionally share variables with their surrounding DSL scope.
SECTIONS = {
    "gemm_prefill": [
        (12, 26, "prepare_activation"), (29, 38, "prepare_weight"),
        (41, 51, "store_output"), (59, 66, "allocate_buffers"),
        (82, 83, "submit_gemm"),
    ],
    "gemm_decode": [
        (15, 16, "partition_rows"), (32, 41, "dot_pair"),
        (42, 49, "reduce_store"), (63, 69, "prepare_input"),
    ],
    "fa_prefill": [
        (19, 41, "alloc_fa_buffers"), (44, 50, "dma_cache"),
        (53, 64, "prefetch_kv"), (67, 105, "prefetch_next"),
        (108, 115, "build_inverse_diagonal"), (118, 173, "softmax_update"),
        (176, 181, "prepare_q"), (184, 187, "prepare_k"),
        (190, 194, "prepare_v"), (197, 205, "store_output"),
        (213, 215, "prepare_scale"), (236, 241, "init_state"),
        (246, 250, "submit_first_qk"), (258, 265, "submit_pv"),
        (271, 275, "submit_next_qk"), (285, 292, "submit_final_pv"),
        (295, 302, "normalize"),
    ],
    "fa_decode": [
        (9, 35, "qk32"), (49, 52, "init_state"),
        (68, 73, "compute_qk"), (74, 78, "apply_mask"),
        (79, 91, "softmax_update"), (92, 100, "pv_update"),
        (107, 109, "normalize_store"), (118, 126, "allocate_buffers"),
    ],
    "gdn_prefill": [
        (9, 17, "dot_pair"), (29, 31, "prepare_inputs"),
        (32, 42, "prepare_gates"), (43, 49, "build_interactions"),
        (50, 60, "project_state"), (61, 64, "build_delta"),
        (65, 69, "forward_substitution"), (70, 76, "compute_store_output"),
        (77, 85, "update_state"), (93, 100, "allocate_buffers"),
    ],
    "gdn_decode": [
        (9, 14, "dot128"), (20, 25, "allocate_local"),
        (30, 34, "prepare_inputs_gates"), (35, 43, "project_state"),
        (44, 48, "build_delta"), (49, 53, "compute_store_output"),
        (54, 56, "update_state"), (64, 67, "allocate_state"),
    ],
}


def extract(name, sections):
    source_path = DSL / name / "kernel.py"
    source = source_path.read_bytes()
    lines = source.decode().splitlines(keepends=True)
    blocks = ROOT / "blocks/hexagon" / name
    skeletons = ROOT / "skeletons/hexagon"
    recipes = ROOT / "recipes"
    for directory in (blocks, skeletons, recipes):
        directory.mkdir(parents=True, exist_ok=True)
    template, bindings, slots = [], {}, {}
    cursor = 0
    for start, end, slot in sorted(sections):
        if start <= cursor or end > len(lines):
            raise ValueError(f"Invalid range: {name}:{start}-{end}")
        fragment = "".join(lines[start - 1:end])
        indent = len(lines[start - 1]) - len(lines[start - 1].lstrip(" "))
        block = textwrap.dedent(fragment)
        # Fragments should be complete statements, not half a control construct.
        ast.parse(block)
        template.extend(lines[cursor:start - 1])
        template.append(" " * indent + "{{block:" + slot + "}}\n")
        (blocks / f"{slot}.py").write_text(block)
        bindings[slot] = f"hexagon/{name}/{slot}.py"
        slots[slot] = {"block": bindings[slot], "source_lines": [start, end],
                       "scope": "module" if indent == 0 else "enclosing DSL scope"}
        cursor = end
    template.extend(lines[cursor:])
    (skeletons / f"{name}.py.tmpl").write_text("".join(template))
    recipe = {"name": f"hexagon.{name}", "skeleton": f"hexagon/{name}.py.tmpl",
              "bindings": bindings, "source": str(source_path.relative_to(ROOT.parent)),
              "source_sha256": hashlib.sha256(source).hexdigest()}
    (recipes / f"{name}.json").write_text(json.dumps(recipe, indent=2) + "\n")
    contract = {"name": f"hexagon.{name}", "slots": slots,
                "contract": "Blocks share the original DSL variable, layout, dtype and numeric contracts. Replace only compatible fragments.",
                "fixed_structure": "Original control flow, worker dispatch, asynchronous dependencies and slot lifetimes remain in the skeleton unless contained in a complete block."}
    (skeletons / f"{name}.json").write_text(json.dumps(contract, indent=2) + "\n")


def main():
    for name, sections in SECTIONS.items():
        extract(name, sections)
        print(f"Extracted {name}: {len(sections)} blocks")


if __name__ == "__main__":
    main()
