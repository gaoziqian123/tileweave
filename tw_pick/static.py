"""Cost of a block program without running it: its object file (the one of the phone package) is disassembled, the packets of every loop are counted and multiplied by how often the loop turns.

    count(object, objdump, call how, turns)  -> dict(packets, hvx, stack, bytes, loops, guessed)     per call of the block, busiest thread
packets  instruction packets (one packet takes at least one cycle; waiting for a result, for memory or for another thread is not in it)
hvx      vector instructions        stack    vector loads and stores of the thread's stack (spilled registers and small arrays)
loops    loops in the code of the block      guessed  those whose number of turns is not in the code
seen     False: the block calls a function of the library for its vector work, nothing is counted
Turns of a loop: a number in the loop instruction, or the last constant put into its register above it.  Where neither exists (the length is computed from the thread number) the loops of
the variant are used: `turns` = (bundles of rows, groups of columns) of the busiest thread, the inner loop takes the columns, the one around it the rows; a loop alone takes both.
The loop around all vector code is the repetition of the measurement and counts once."""
import re
import subprocess

INS = re.compile(r"^\s*([0-9a-f]+):\s(.*)$")


def functions(obj, objdump):
    """{name: [(address, [instructions])]} packet by packet"""
    out, now, pack = {}, None, None
    for l in subprocess.run([str(objdump), "-d", "--no-show-raw-insn", str(obj)], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", l)
        if m:
            now = out[m[1]] = []
            continue
        m = INS.match(l)
        if not m or now is None:
            continue
        text = m[2].strip()
        if text.startswith("{"):
            pack = (int(m[1], 16), [])
            now.append(pack)
        end = "}" in text
        tail = text.split("}")[1] if end else ""
        pack[1].extend(x.strip() for x in text.strip("{ ").split("}")[0].split(";") if x.strip() and not x.strip().startswith("immext"))
        if tail.strip():
            pack[1].append(tail.strip())                                       # :endloop0
    return out


def loops_of(ps):
    """[(first, last, turns or None)] as packet numbers"""
    at, out, value, start = {a: k for k, (a, _) in enumerate(ps)}, [], {}, {}
    for k, (a, ins) in enumerate(ps):
        for x in ins:
            m = re.match(r"(?:p3 = sp\dloop0|loop([01]))\((?:0x)?([0-9a-f]+)[^,]*,\s*(#(?:0x)?[0-9a-f]+|r\d+)\)", x)
            if m:
                n = int(m[3].strip("#"), 16) if m[3][0] == "#" else value.get(m[3])
                start[m[1] or "0"] = (at.get(int(m[2], 16)), n)
            for e in re.findall(r":endloop([01]+)", x):
                for d in sorted(set(e)):
                    if d in start and start[d][0] is not None:
                        out.append((start[d][0], k, start[d][1]))
            m = re.search(r"jump(?::n?t)?\s+0x([0-9a-f]+)", x)
            if m and at.get(int(m[1], 16), k + 1) <= k:
                out.append((at[int(m[1], 16)], k, None))
        for x in ins:                                                          # constants, valid from the next packet on
            m = re.match(r"(r\d+) = ##?(-?)(?:0x)?([0-9a-f]+)$", x)
            if m:
                value[m[1]] = None if m[2] else int(m[3], 16)
            else:
                m = re.match(r"(?:if \([^)]*\) )?(r\d+)(?::(\d+))? [+\-&|^]?=", x)
                if m:
                    value.pop(m[1], None)
                    if m[2]:
                        value.pop(f"r{m[2]}", None)
    return out


def count(obj, objdump, how, turns):
    fs = functions(obj, objdump)
    if how == "main":
        body = {n: p for n, p in fs.items() if not n.endswith("_callback")}
    else:
        body = {n: p for n, p in fs.items() if n.endswith("_callback")}
    total = dict(packets=0.0, hvx=0.0, stack=0.0, bytes=0, loops=0, guessed=0, seen=False)
    for ps in body.values():
        vec = [k for k, (_, ins) in enumerate(ps) if any(re.search(r"\bv\d+|\bq[0-3]\b|vmem", x) for x in ins)]
        if not vec:
            continue
        total["seen"] = True
        ls = sorted(set(loops_of(ps)), key=lambda l: (l[0], -l[1]))
        best = {}
        for a, b, n in ls:                                                     # one loop per range
            best[a, b] = n if best.get((a, b)) is None else best[a, b]
        ls = [(a, b, n) for (a, b), n in best.items()]
        inner_vec = lambda l: [k for k in vec if l[0] <= k <= l[1]]
        ls = [l for l in ls if inner_vec(l)]
        reps = None
        if how != "team":
            outer = [l for l in ls if len(inner_vec(l)) >= .9 * len(vec) and l[2] is None and not any(o != l and o[0] <= l[0] and l[1] <= o[1] for o in ls)]
            reps = outer[0] if outer else None
        times = [1.0] * len(ps)
        for l in ls:
            if l == reps:
                continue
            total["loops"] += 1
            n = l[2]
            if n is None:
                total["guessed"] += 1
                rows, cols = turns
                inside = [o for o in ls if o != l and l[0] <= o[0] and o[1] <= l[1]]
                around = [o for o in ls if o not in (l, reps) and o[0] <= l[0] and l[1] <= o[1]]
                n = rows * cols if not inside and not around else cols if not inside else rows if not around else 1
            for k in range(l[0], l[1] + 1):
                times[k] *= max(n, 1)
        frame, first = {"r29", "r30"}, min(vec)
        for k, (_, ins) in enumerate(ps):
            for x in ins:
                m = re.match(r"(r\d+) = (?:add|and|memw)?\(?(r\d+)[,)+]?", x)
                if m and re.match(r"r\d+ = (add|and)\(r(29|30),", x):
                    frame.add(m[1])
                elif re.match(r"(r\d+)(:\d+)? = ", x) and not re.match(r"(r\d+) = (add|and)\(\1,", x):
                    frame.discard(re.match(r"(r\d+)", x)[1])
            if k < first and not any(l[0] <= k <= l[1] for l in ls):
                continue
            total["packets"] += times[k]
            for x in ins:
                if re.search(r"\bv\d+|\bq[0-3]\b|vmem", x):
                    total["hvx"] += times[k]
                    m = re.search(r"vmemu?\((r\d+)", x)
                    if m and m[1] in frame:
                        total["stack"] += times[k]
        total["bytes"] += ps[-1][0] - ps[0][0]
    return total
