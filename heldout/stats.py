"""Author-side counts of a held-out TileWeave input with the unchanged counting code (tw.count.author): tw.count
looks for HERE/examples/<k>.py and HERE/configs/<k>.json, so a scratch HERE with links to the held-out files is used.
usage: python3 -m heldout.stats SCRATCH NAME INPUT.py CONFIG.json GENERATED_ROOT [HANDWRITTEN.py]"""
import json
import os
import sys

sys.dont_write_bytecode = True
from tw import count


def main(scratch, name, src, config, root, hand=None):
    os.makedirs(f"{scratch}/examples", exist_ok=True)
    os.makedirs(f"{scratch}/configs", exist_ok=True)
    for d, s, suffix in (("examples", src, "py"), ("configs", config, "json")):
        p = f"{scratch}/{d}/{name}.{suffix}"
        if os.path.lexists(p):
            os.remove(p)
        os.symlink(os.path.abspath(s), p)
    count.HERE = scratch
    a = count.author(name)
    g = count.generated(name, root, a)
    a.pop("texts")
    row = dict(author=a, generated=g)
    if hand:
        count.ENTRY[name] = name
        row["handwritten"] = count.handwritten(name, hand)
    print(json.dumps(row, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
