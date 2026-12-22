"""Compose TileLang source without importing or executing it."""

import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SLOT = re.compile(r"^(?P<indent>[ \t]*)\{\{block:(?P<name>[A-Za-z_]\w*)\}\}[ \t]*$", re.MULTILINE)


def resolve_under(directory, name):
    base = ROOT / directory
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside {directory}: {name}")
    return path


def render(recipe_path):
    recipe = json.loads(Path(recipe_path).read_text())
    template = resolve_under("skeletons", recipe["skeleton"]).read_text()
    bindings = recipe["bindings"]
    slots = {match["name"] for match in SLOT.finditer(template)}
    if slots != set(bindings):
        raise ValueError(f"Binding mismatch: missing={slots - set(bindings)}, extra={set(bindings) - slots}")

    def insert(match):
        block = resolve_under("blocks", bindings[match["name"]]).read_text()
        if "{{block:" in block:
            raise ValueError("Nested block placeholders are not supported")
        # Remove exactly the final newline: the template owns the slot newline.
        if block.endswith("\n"):
            block = block[:-1]
        return "\n".join(match["indent"] + line if line else "" for line in block.split("\n"))

    source = SLOT.sub(insert, template)
    if "{{block:" in source:
        raise ValueError("Malformed or unresolved block placeholder")
    language = recipe.get("language", "tilelang-h")
    if language == "tilelang-h":
        compile(source, recipe.get("name", "<tileweave>"), "exec")
    elif language != "opencl-c":
        raise ValueError(f"Unsupported source language: {language}")
    return source


def family_recipe(family, backend):
    manifest = json.loads(resolve_under("families", family + ".json").read_text())
    if backend not in manifest["backends"]:
        raise ValueError(f"Unsupported backend {backend!r} for family {family!r}")
    return resolve_under("recipes", manifest["backends"][backend]["recipe"])


def validate_family(path):
    manifest = json.loads(Path(path).read_text())
    stages = manifest["stages"]
    if len(stages) != len(set(stages)):
        raise ValueError("Duplicate logical stage")
    for backend, binding in manifest["backends"].items():
        recipe = json.loads(family_recipe(manifest["family"], backend).read_text())
        if set(binding["stages"]) != set(stages):
            raise ValueError(f"{backend}: incomplete stage bindings")
        assigned = [slot for stage in stages for slot in binding["stages"][stage]]
        if any(not binding["stages"][stage] for stage in stages):
            raise ValueError(f"{backend}: empty stage binding")
        if len(assigned) != len(set(assigned)) or set(assigned) != set(recipe["bindings"]):
            raise ValueError(f"{backend}: stages must cover each source slot exactly once")
        render(family_recipe(manifest["family"], backend))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    compose = sub.add_parser("render")
    compose.add_argument("recipe", type=Path, nargs="?")
    compose.add_argument("--family")
    compose.add_argument("--backend")
    compose.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        for directory, pattern in [("blocks", "*"), ("skeletons", "*.tmpl")]:
            print(f"{directory}:")
            for path in sorted((ROOT / directory).rglob(pattern)):
                if path.is_file():
                    print(f"  {path.relative_to(ROOT / directory)}")
    else:
        if args.family:
            if args.recipe or not args.backend:
                parser.error("--family requires --backend and no positional recipe")
            try:
                validate_family(resolve_under("families", args.family + ".json"))
                args.recipe = family_recipe(args.family, args.backend)
            except (ValueError, FileNotFoundError) as error:
                parser.error(str(error))
        elif args.backend or not args.recipe:
            parser.error("provide a recipe, or --family with --backend")
        source = render(args.recipe)
        if args.output:
            args.output.write_text(source)
        else:
            print(source, end="")


if __name__ == "__main__":
    main()
