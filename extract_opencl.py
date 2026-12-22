"""Extract the pinned, device-validated MNN source; never rewrite upstream."""

import hashlib
import json

from weave import ROOT

SOURCE = ROOT.parent / "gpu/mnn-fa"
SECTIONS = [
    (250, 261, "allocate_local"),
    (263, 299, "prepare_q"),
    (301, 340, "init_state"),
    (345, 368, "compute_qk"),
    (371, 444, "online_softmax"),
    (446, 483, "update_pv"),
    (487, 523, "normalize_store"),
]


def main():
    provenance = json.loads((SOURCE / "sources.json").read_text())
    filename = "attention_flash_prefill_buf.cl"
    raw = (SOURCE / filename).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != provenance["files"][filename]["sha256"]:
        raise ValueError("MNN source changed: review extraction ranges first")
    lines = raw.decode().splitlines(keepends=True)
    blocks = ROOT / "blocks/opencl/fa_prefill"
    skeletons = ROOT / "skeletons/opencl"
    support = ROOT / "support/opencl"
    for directory in (blocks, skeletons, support):
        directory.mkdir(parents=True, exist_ok=True)
    template, bindings, ranges = [], {}, {}
    cursor = 0
    for start, end, slot in SECTIONS:
        # Keep original indentation, including column-zero preprocessor lines.
        template.extend(lines[cursor:start - 1])
        template.append("{{block:" + slot + "}}\n")
        (blocks / (slot + ".cl")).write_text("".join(lines[start - 1:end]))
        bindings[slot] = f"opencl/fa_prefill/{slot}.cl"
        ranges[slot] = [start, end]
        cursor = end
    template.extend(lines[cursor:])
    (skeletons / "fa_prefill.cl.tmpl").write_text("".join(template))
    support_files = {}
    for name in ("layout.cl", "MNN-LICENSE.txt", "sources.json"):
        data = (SOURCE / name).read_bytes()
        (support / name).write_bytes(data)
        support_files[name] = hashlib.sha256(data).hexdigest()
    recipe = dict(name="opencl.fa_prefill", language="opencl-c",
                  skeleton="opencl/fa_prefill.cl.tmpl", bindings=bindings,
                  source="gpu/mnn-fa/" + filename, source_sha256=digest,
                  source_lines=ranges, mnn_commit=provenance["mnn_commit"],
                  support_sha256=support_files,
                  support_note="layout.cl and host build macros are support, not FA stages; see gpu/mnn-fa/report.json build options")
    (ROOT / "recipes/opencl_fa_prefill.json").write_text(json.dumps(recipe, indent=2) + "\n")


if __name__ == "__main__":
    main()
