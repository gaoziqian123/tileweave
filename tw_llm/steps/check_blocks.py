"""The buffers a block's code touches (b.<name>) against the reads / writes of the serial program.   usage: python3 check_blocks.py <examples/case.py[:variant]>
A name in the code that the serial program does not list is an error (the plan check would not see that dependence); a listed name the code
does not touch is reported (it only makes the schedule stricter).  Matrix blocks: dst= is a write, lhs= / rhs= reads; vector blocks: the names
inside H.store_vector / zip_store / tile_store / convert_layout(dst) / pack targets are not told apart from reads, so only the union is checked."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import program as P


def main(path):
    pr = P.load(path)
    d, bad = pr.home / pr.m.BLOCK_DIR, 0
    for b in pr.order:
        x = pr.blocks[b]
        f = d / f"{b}.py"
        text = f.read_text() if f.exists() else x["call"]
        used = set(re.findall(r"\bb\.(\w+)", text)) | set(re.findall(r"\bb\.(\w+)", x["call"]))
        temps = {w for w, y in pr.buf.items() if y.get("temp")}
        declared = set(pr.reads[b]) | set(pr.writes[b])
        extra = used - declared - temps - set(x.get("unused", []))
        never = {w for w in declared if w in pr.buf and not pr.buf[w].get("temp")} - used
        if pr.engine[b] == "matrix":
            dst = set(re.findall(r"dst=b\.(\w+)", text)) - set(x.get("unused", []))
            src = set(re.findall(r"(?:lhs|rhs)=b\.(\w+)", text)) - set(x.get("unused", []))
            extra |= (dst - set(pr.writes[b])) | (src - set(pr.reads[b]) - set(pr.writes[b]))       # an operand written earlier in the same block is its own
        bad += bool(extra)
        print(f"{b:13s} {'ERROR' if extra else 'ok   '} touches {sorted(used - temps)}" + (f"  NOT DECLARED {sorted(extra)}" if extra else "") + (f"  declared, not touched {sorted(never)}" if never else ""))
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
