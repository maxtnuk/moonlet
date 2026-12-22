#!/usr/bin/env python3
"""Make invalid/ and invalid.tsv: each file is one of valid/ with exactly one mistake put in.

  make_invalid.py <output folder> <output tsv>      (neither may exist; compare with the ones here using diff)

A case is (name, base, rule broken, class, edits, note).
edits = {(binary, instruction): None (delete the line) | "new line" | [(old, new), ...] (replace within the line)}
      or (binary, "+"): [lines to add, ...], or "*": [(old, new), ...] (in every instruction line),
      or "topology": [(old, new), ...] (in the topology section). Lines are written without the name of the binary.
      Text to replace that is not found is an error, so an edit can never silently do nothing.
The changed instructions are put in canonical order again (SPEC.md 1.2), so the order is never a second mistake.
Classes, i.e. what is needed to see the mistake (SPEC.md section 4):
  T the program section alone    L the topology too    V only running it    U not decided whether it is a mistake
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HC, F3, FD, RK = "hidden-chip", "ffn-chip-3", "ffn-chip-node", "hidden-ffn-rack3"
OP, PK, ST, NP, VD, P2 = "ops-kv-g", "ops-pad-kv", "stage-2", "norm-pad", "vocab-digits-n2c2", "pp-node2"

CASES = [
    # grammar, names, dependencies
    ("f1-brace", HC, "F1", "T", {("chip", "m1"): [("ffn:16}", "ffn:16")]}, "the closing } of the type is missing"),
    ("f1-wait-tail", HC, "F1", "T", {("nvswitch", "ar1"): [("chip:m1)", "chip:m1@all)")]},
     "a wait tail @all, which is not part of the grammar"),
    ("f2-op", HC, "F2", "T", {("chip", "m1"): [("matmul", "matmull")]}, "unknown instruction"),
    ("f3-dup-id", HC, "F3", "T", {("chip", "ld2"): [("ld2:", "ld1:")], ("chip", "m1"): [(", chip:ld2", "")]}, "two instructions with the same name in one binary"),
    ("f4-dup-value", HC, "F4", "T",
     {("nvswitch", "+"): ["ar2: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} f64 ^  after(chip:m1)"]}, "two instructions make the value y"),
    ("f5-after-unknown", HC, "F5", "T", {("nvswitch", "ar1"): [("after(chip:m1)", "after(chip:m1, chip:m2)")]}, "after names an instruction that does not exist"),
    ("f6-after-cycle", HC, "F6", "T", {("chip", "m1"): [("chip:ld2)", "chip:ld2, nvswitch:ar1)")]}, "after forms a cycle"),
    ("f7-load-drop", HC, "F7", "T", {("chip", "ld1"): None, ("chip", "m1"): [("chip:ld1, ", "")]}, "a load is missing"),
    ("f8-after-drop", HC, "F8", "T", {("nvswitch", "ar1"): [("  after(chip:m1)", "")]}, "after is missing"),
    ("f8-after-drop-one", OP, "F8", "T", {("chip", "m3"): [(", chip:e8)", ")")]}, "one of two after entries is missing"),
    # marks
    ("n1-digit-twice", HC, "N1", "T", {("chip", "ld1"): [("tok:8,", "tok:8/chip,")]}, "chip splits two axes at once"),
    ("n1-level-and-digit", OP, "N1", "T", {("chip", "ld4"): [("(node·chip⟨4⟩)", "(chip·chip⟨4⟩)")]}, "chip and a digit of it split one axis"),
    ("n2-size", HC, "N2", "T", {("nvswitch", "ar1"): [("ffn:16", "ffn:12")]}, "the same axis has different sizes on different lines"),
    ("n4-caret-split", OP, "N4", "T", {("chip", "m2"): [("^chip⟨2⟩", "^chip⟨4⟩")]}, "a digit that splits an axis is marked ^"),
    ("n6-pad-note", F3, "N6", "T", {("chip", "m1"): [("▹18{0}", "▹18{1}")]}, "the padding value in the type changes along the way"),
    # operands
    ("o1-axis-order", HC, "O1", "T", {("chip", "m1"): [("x[tok, hidden/chip]", "x[hidden/chip, tok]")]}, "operand axes are in a different order from the line that made the value"),
    ("o2-operand-whole", OP, "O2", "T", {("chip", "e3"): [("g/chip⟨2⟩, hd]", "g, hd]")]}, "a split value is read as if it were whole"),
    ("o3-read-partial", OP, "O3", "T", {("chip", "e12"): [("o[tok", "o.c1[tok"), ("ib:ar2", "nvswitch:ar1")]}, "a value is read before it has been reduced over node"),
    ("o4-owner", P2, "O4", "T", {("chip", "e1@2"): [("@node:1", "@node:0")]}, "the first instruction on the receiving side names the wrong owner"),
    ("o4-send-drop", P2, "O4", "T",
     {("ib", "sd1@1"): None, ("chip", "e1@2"): [("r@1.to1[", "r@1["), ("ib:sd1@1", "chip:e10@1")],
      ("chip", "e10@2"): [("r@1.to1[", "r@1["), ("ib:sd1@1", "chip:e10@1")]}, "the send at a layer boundary is missing"),
    # compute instructions
    ("mm1-contract", HC, "MM1", "T", {("chip", "m1"): [("contract=hidden", "contract=tok")]}, "the contracted axis is missing from one input"),
    ("mm1-pad-drop", RK, "MM1", "T",
     {("chip", "pd1"): None, ("chip", "m1"): [("x.pd[", "x["), ("chip:pd1", "chip:ld1")]}, "only one side of a contraction is padded"),
    ("mm2-tail-caret", HC, "MM2", "T", {("chip", "m1"): [("+chip", "^")]}, "a partial sum is marked ^"),
    ("mm2-reduce-drop", HC, "MM2", "T",
     {("chip", "m1"): "m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y : {tok:8, ffn:16} f64 ^  after(chip:ld1, chip:ld2)",
      ("nvswitch", "ar1"): None}, "the all_reduce is missing and the partial sum is declared whole"),
    ("mm2-split-lost", F3, "MM2", "T", {("chip", "m1"): [("{0}/chip} f64", "{0}} f64 ^")]}, "/chip disappears from the output"),
    ("ew1-pair", OP, "EW1", "T", {("chip", "e7"): [("k0[tok, kv/(node·chip⟨4⟩), hd]", "k0[tok, kv, hd]")]}, "the two addends are split differently"),
    ("ew2-out-axes", OP, "EW2", "T", {("chip", "e2"): [("n : {tok:4, hidden:4}", "n : {hidden:4}")]}, "an axis is missing from the output"),
    ("nm1-softmax-split", OP, "NM1", "T", {("chip", "e9"): [("over=t", "over=kv")]}, "softmax over a split axis (would normalise within each piece only)"),
    ("nm1-softmax-pad", PK, "NM1", "T",
     {("chip", "e9"): [("over=t", "over=kv")]}, "softmax over a padded and split axis"),
    ("pm1-perm-split", OP, "PM1", "T", {("chip", "e3"): [("axis=hd", "axis=kv")]}, "permutation of a split axis"),
    ("pm3-odd", OP, "PM3", "T", {"*": [("hd:2", "hd:3")]}, "an axis with an odd size cannot be cut into two halves"),
    ("ap1-silu-shape", OP, "AP1", "T", {("chip", "e10"): [("b : {tok:4,", "b : {tok:4, t:4,")]}, "the output of silu gains an axis"),
    ("rn1-rename-exists", OP, "RN1", "T", {("chip", "e8"): [("tok→t", "tok→hd")]}, "rename to an axis name that already exists"),
    ("lk2-lookup-plus", VD, "LK2", "T", {("chip", "e1"): [("+node +chip", "^node +chip")]}, "lookup in a split table, but +node is missing"),
    ("ss2-sumsq-plus", NP, "SS2", "T", {("chip", "e1"): [("+node", "^node")]}, "sum of squares over a split axis, but +node is missing"),
    ("ra3-n", NP, "RA3", "T", {("chip", "e2"): [("n=8", "n=12")]}, "the mean divides by the padded size"),
    ("o3-ss-partial", NP, "O3", "T", {("chip", "e2"): [("xn.ss[tok]", "xn.ss.c1[tok]"), ("ib:ar2", "nvswitch:ar1")]}, "normalises with a sum of squares that is not fully reduced"),
    ("ld1-name", HC, "LD1", "T", {("chip", "ld1"): [("load x ←", "load W ←")]}, "the input read and the output have different names"),
    ("ld2-plus", HC, "LD2", "T", {("chip", "ld1"): [("hidden:4/chip} f64", "hidden:4} f64 +chip")]}, "the output of a load is a partial sum"),
    # padding
    ("pd2-size", F3, "PD2", "T", {("chip", "pd1"): [("16→18", "16→21")]}, "the pad fields disagree with the type"),
    ("pd3-value-trimmed", F3, "PD3", "T", {("chip", "pd1"): [("value=0", "value=1")]}, "wrong padding value in cells that are trimmed later: the results do not show it"),
    ("pd3-value-one", RK, "PD3", "T", {("chip", "pd1"): [("value=0", "value=1")]}, "1 on one side of a contraction only: multiplied by 0 on the other side, so the results do not show it"),
    ("pd3-value-both", RK, "PD3", "T", {("chip", "pd1"): [("value=0", "value=1")], ("chip", "pd3"): [("value=0", "value=1")]}, "1 on both sides of a contraction: the results are wrong"),
    ("pd4-value-consistent", RK, "PD4", "T",
     {("chip", "pd1"): [("value=0", "value=1"), ("▹6{0}", "▹6{1}")],
      ("chip", "pd3"): [("value=0", "value=1"), ("▹6{0}", "▹6{1}")]}, "the types agree with the value, but it is still not the identity of the sum"),
    ("tr1-early", F3, "TR1", "T",
     {("chip", "tr1"): "tr1: trim y.s axis=ffn → y.g : {tok:8, ffn:16/chip} f64  after(chip:m1)",
      ("nvswitch", "ag1"): "ag1: all_gather y.g group=chip axis=ffn order=[0 1 2] → y : {tok:8, ffn:16} f64 ^  after(chip:tr1)"}, "trim before the pieces are gathered"),
    ("tr2-still-padded", F3, "TR2", "T", {("chip", "tr1"): [("ffn:16}", "ffn:16▹18{0}}")]}, "the type is still padded after trim"),
    # communication
    ("ar2-group", OP, "AR2", "T", {("nvswitch", "ar1"): [("group=chip", "group=node")]}, "the group reduced and the + that disappears are different"),
    ("ar1-twice", HC, "AR1", "T",
     {("nvswitch", "ar1"): [("→ y :", "→ y.c1 :")],
      ("nvswitch", "+"): ["ar2: all_reduce y.c1 group=chip op=sum → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)"]}, "a value that is already whole is summed again"),
    ("ar5-stage-drop", ST, "AR5", "T",
     {("nvlink", "ar1"): [("→ y.p1 :", "→ y :"), ("+chip", "^")], ("pcie", "ar2"): None}, "the second of two stages is missing and the value is declared whole"),
    ("ag3-digit-order", FD, "AG3", "T",
     {("nvswitch", "ag2"): "ag2: all_gather y.s group=chip axis=ffn order=[0 1] → y.c1 : {tok:8, ffn:16/node} f64  after(chip:m1)",
      ("ib", "ag1"): "ag1: all_gather y.c1 group=node axis=ffn order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ag2)"}, "gathers the most significant digit first"),
    ("ag4-order-dup", F3, "AG4", "T", {("nvswitch", "ag1"): [("[0 1 2]", "[0 1 1]")]}, "the same device twice in order"),
    ("ag4-no-order", F3, "AG4", "T", {("nvswitch", "ag1"): [(" order=[0 1 2]", "")]}, "the order field is missing"),
    ("ag5-order-rev", F3, "AG5", "T", {("nvswitch", "ag1"): [("[0 1 2]", "[2 1 0]")]}, "the pieces are concatenated in reverse"),
    ("sd3-to-self", P2, "SD3", "T", {("ib", "sd1@1"): [("to=1", "to=0"), ("@node:1", "@node:0")]}, "sends to the sender itself"),
    ("sd1-owner", P2, "SD1", "T", {("ib", "sd1@1"): [("from=0 to=1", "from=1 to=0")]}, "from and to are the reverse of the owner marks"),
    ("n3-pad-down", F3, "N3", "T", {"*": [("▹18", "▹15"), ("→18", "→15")]}, "the padded size is smaller than the actual size"),
    ("lk1-axis", VD, "LK1", "T", {("chip", "e1"): [("axis=vocab", "axis=tok")]}, "lookup along an axis the table does not have"),
    ("ss1-whole", NP, "SS1", "T", {("chip", "e1"): [("over=hidden", "over=tok")]}, "sum of squares over an axis that is not split"),
    ("ra1-ss-shape", NP, "RA1", "T", {("chip", "e2"): [("xn.ss[tok]", "x[tok, hidden]"), ("ib:ar2", "chip:ld1")]}, "a value of the wrong shape in place of the sum of squares"),
    ("pd1-again", F3, "PD1", "T",
     {("chip", "+"): ["pd2: pad W.pd axis=ffn 16→18 value=0 → W.pd2 : {hidden:4, ffn:16▹18{0}/chip} f64  after(chip:pd1)"],
      ("chip", "m1"): [("W.pd[", "W.pd2["), ("chip:pd1", "chip:pd2")]}, "pads an axis that is already padded"),
    ("pd5-split-whole", F3, "PD5", "T", {("chip", "pd1"): [("hidden:4,", "hidden:4/chip,")], ("chip", "m1"): [("W.pd[hidden,", "W.pd[hidden/chip,"), ("x[tok, hidden]", "x[tok, hidden/chip]")]},
     "a whole, unpadded axis becomes split at a pad"),
    ("ar3-op", HC, "AR3", "T", {("nvswitch", "ar1"): [("op=sum", "op=max")]}, "reduces a partial sum with max"),
    ("ar4-stage-open", ST, "AR4", "T",
     {("pcie", "ar2"): [("group=chip[{0 2}{1 3}]", "group=chip")]}, "a value between stages is read by an all_reduce that is not a stage (adds the same shares twice)"),
    ("ar4-stage-two-readers", ST, "AR4", "T",
     {("pcie", "+"): ["ar3: all_reduce y.p1 group=chip op=sum → z : {tok:4, ffn:4} f64 ^  after(nvlink:ar1)"]},
     "a value between stages is read by the next stage, and also by an all_reduce that is not one"),
    ("ar5-stage-device-twice", ST, "AR5", "T", {("pcie", "ar2"): [("{0 2}{1 3}", "{0 2}{0 2}{1 3}")]}, "devices 0 and 2 are in two groups of one stage"),
    ("ag1-axis", F3, "AG1", "T", {("nvswitch", "ag1"): [("axis=ffn", "axis=tok")]}, "gathers an axis that is not split"),
    ("ag2-still-split", FD, "AG2", "T", {("nvswitch", "ag2"): [("ffn:16} f64 ^", "ffn:16/chip} f64")]}, "gathered, but the output is still split"),
    ("sd2-shape", P2, "SD2", "T", {("ib", "sd1@1"): [("hidden:4}", "hidden:4/chip}")]}, "the shape changes in a send"),
    # need the topology
    ("l2-count", HC, "L2", "L", {"topology": [("chip × 2", "chip × 3")]}, "same program as the base, but with 3 chips: hidden 4 does not divide"),
    ("l1-level-name", HC, "L1", "L", {"*": [("/chip", "/tile"), ("+chip", "+tile"), ("group=chip", "group=tile")]}, "a level that does not exist; all lines agree with each other"),
    ("l3-pad-more", F3, "L3", "L", {"*": [("▹18", "▹21"), ("→18", "→21")]}, "pads further than needed (still a multiple of 3)"),
    ("l4-owner-range", P2, "L4", "L", {"*": [("@node:1", "@node:2"), ("to=1", "to=2")]}, "owner 2 where only nodes 0 and 1 exist"),
    ("l5-wrong-file", OP, "L5", "L",
     {("nvswitch", "ar1"): None, ("ib", "+"): ["ar1: all_reduce o.p group=chip op=sum → o.c1 : {tok:4, hidden:4} f64 +node ^chip⟨4⟩ ^chip⟨2⟩  after(chip:m5)"],
      ("ib", "ar2"): [("nvswitch:ar1", "ib:ar1")]}, "a sum across chips is placed in the ib binary"),
    ("l6-order-short", F3, "L6", "L", {("nvswitch", "ag1"): [("[0 1 2]", "[0 1]")]}, "order names two devices only; 18 also divides by 2, so the program alone looks fine"),
    ("ar5-stage-groups", ST, "AR5", "T", {("pcie", "ar2"): [("{0 2}{1 3}", "{0 1}{2 3}")]}, "the second stage has the same groups as the first"),
    ("l7-stage-short", ST, "L7", "L",
     {("nvlink", "ar1"): [("[{0 1}{2 3}]", "[{0 1}]"), ("→ y.p1 :", "→ y :"), ("+chip", "^")], ("pcie", "ar2"): None}, "devices 2 and 3 never appear in the stage groups"),
    ("l9-stage-part", OP, "L9", "L",
     {("chip", "+"): ["m6: matmul k0[tok, kv/(node·chip⟨4⟩), hd], k2[tok, kv/(node·chip⟨4⟩), hd] contract=kv,hd → u.p : {tok:4} f64 +node +chip⟨4⟩ ^chip⟨2⟩  after(chip:m2, chip:e6)"],
      ("nvswitch", "+"): ["ar2: all_reduce u.p group=chip[{0 1 2 3 4 5 6 7}] op=sum → u : {tok:4} f64 +node ^chip⟨4⟩ ^chip⟨2⟩  after(chip:m6)"]},
     "chips 0 and 1 hold the same part of the sum, so all parts are added twice"),
    ("l5-wrong-switch", "ops-innet", "L5", "L",
     {("sw.node", "nr1"): None, ("sw.pod", "nr2"): [("sw.node:nr1", "sw.pod:nr1")],
      ("sw.pod", "+"): ["nr1: switch_reduce o.p group=chip op=sum → o.c1 : {tok:4, hidden:4} f64 +node ^chip⟨4⟩ ^chip⟨2⟩  after(chip:m5)"]}, "the sum across chips is placed in the switch that connects nodes"),
    ("l8-outer-first", OP, "L8", "L",
     {("ib", "ar2"): "ar2: all_reduce o.p group=node op=sum → o.c1 : {tok:4, hidden:4} f64 ^node +chip⟨4⟩ +chip⟨2⟩  after(chip:m5)",
      ("nvswitch", "ar1"): "ar1: all_reduce o.c1 group=chip op=sum → o : {tok:4, hidden:4} f64 ^  after(ib:ar2)",
      ("chip", "e12"): [("ib:ar2", "nvswitch:ar1")]}, "reduces the outer level first; the sum is the same"),
    # needs the split line, which is in the program
    ("ag5-digits-order", "ffn-digits", "AG5", "T", {("nvswitch", "ag1"): [("[0 2 4 1 3 5]", "[0 1 2 3 4 5]")]}, "number order, but the digits of the axis are not in the order of the split line"),
    # visible only in the values
    ("v-op", OP, "-", "V", {("chip", "e11"): [("add a", "mul a")]}, "mul instead of add"),
    ("v-operand", OP, "-", "V", {("chip", "e7"): [("k0[", "k2[")]}, "reads a different value of the same type"),
    ("v-norm", OP, "-", "V", {("chip", "e1"): [("rmsnorm", "softmax"), (" eps=1e-5", "")]}, "a different function with the same types"),
    ("v-op-drop", OP, "-", "V", {("chip", "e10"): None, ("chip", "e11"): [("b[", "a["), (", chip:e10", "")]}, "a silu is left out and the ends are joined"),
    ("v-weight", NP, "-", "V", {("chip", "e4"): [("x.pd[", "xn["), ("chip:pd1", "chip:e2")]}, "the residual adds xn instead of x"),
    # rule undecided
    ("u-caret-drop", OP, "N5", "U", {("chip", "m2"): [(" ^chip⟨2⟩", "")]}, "the ^ mark of a replicated digit is missing"),
    ("u-load-whole", OP, "LD3", "U", {("chip", "ld3"): [("kv:8/(node·chip⟨4⟩), g:2/chip⟨2⟩, hd:2} f64", "kv:8, g:2, hd:2} f64 ^")]}, "a weight is loaded whole and cut where it is used"),
    ("u-gather-drop", F3, "RT2", "U",
     {("chip", "m1"): [("y.s :", "y :")], ("nvswitch", "ag1"): None, ("chip", "tr1"): None}, "the final all_gather and trim are missing"),
    ("u-trim-drop", F3, "RT2", "U", {("nvswitch", "ag1"): [("→ y.g", "→ y")], ("chip", "tr1"): None}, "the final trim is missing, so the result stays padded"),
    ("u-dead", HC, "RT1", "U",
     {("chip", "+"): ["m2: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → z.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)"]}, "a partial sum that nothing reads"),
]


def read(path):
    """The parts of a system file: the topology section, the split lines, {binary: [instruction line]}, the return line."""
    top, program = open(path, encoding="utf-8").read().split("\nprogram\n")
    lines = [l[2:] for l in program.splitlines()]
    splits = [l for l in lines if l.startswith("split ")]
    files = {}
    for l in lines[len(splits):-1]:
        binary, line = l.split(":", 1)
        files.setdefault(binary, []).append(line)
    return top, splits, dict(sorted(files.items())), lines[-1]


def order(queues):
    """One pass of the procedure of SPEC.md 1.2. A queue holds the (binary, line) of one binary; the leaf is the last queue."""
    name = lambda x: x[0] + ":" + x[1].split(": ")[0]
    after = lambda x: re.findall(r"[\w.]+:\w+(?:@\d+)?", x[1].partition("  after(")[2])
    out, queues = [], [list(q) for q in queues]
    while any(queues):
        left = {name(x) for q in queues for x in q}
        ready = lambda x: not left.intersection(after(x))
        heads, rest = [q[0] for q in queues if q], [x for q in queues for x in q]
        x = next(filter(ready, heads), None) or next(filter(ready, rest), None) or heads[0]
        next(q for q in queues if x in q).remove(x)
        out.append(x)
    return out


def text(top, splits, files, ret):
    leaf = re.search(r"level (\w+) device", top)[1]
    binaries = sorted(files, key=lambda b: (b == leaf, b))
    once = order([[(b, l) for l in files[b]] for b in binaries])
    lines = order([[x for x in once if x[0] == b] for b in binaries])
    return top + "\nprogram\n" + "".join(f"  {l}\n" for l in splits + [f"{b}:{l}" for b, l in lines] + [ret])


def apply(files, edits, name):
    """Edit files, {binary: [instruction line]}, in place. Returns the names (binary:instruction) of the changed lines."""
    ids = lambda l: l.split(":")[0]
    note = []

    def sub(line, pairs):
        for a, b in pairs:
            if a not in line:
                raise SystemExit(f"{name}: '{a}' not in line: {line}")
            line = line.replace(a, b)
        return line

    for key, ed in edits.items():
        if key == "*":
            for b, ls in files.items():
                for k, l in enumerate(ls):
                    if not any(a in l for a, _ in ed):
                        continue
                    for a, c in ed:
                        l = l.replace(a, c)
                    ls[k] = l
                    note.append(f"{b}:{ids(l)}")
            continue
        b, i = key
        ls = files.setdefault(b, [])
        if i == "+":
            ls += ed
            note += [f"+{b}:{ids(l)}" for l in ed]
            continue
        hit = [k for k, l in enumerate(ls) if ids(l) == i]
        if len(hit) != 1:
            raise SystemExit(f"{name}: {b}:{i} matches {len(hit)} lines")
        k = hit[0]
        if ed is None:
            del ls[k]
            note.append(f"-{b}:{i}")
        else:
            new = ed if isinstance(ed, str) else sub(ls[k], ed)
            if new == ls[k]:
                raise SystemExit(f"{name}: nothing changed in {b}:{i}")
            ls[k] = new
            note.append(f"{b}:{i}")
    return note


def main():
    out, tsv = sys.argv[1:]
    for p in (out, tsv):
        if os.path.exists(p):
            raise SystemExit(p + " already exists, not written")
    os.makedirs(out)
    rows = ["name\tbase\tchanged\trule\tclass\tnote"]
    for name, base, rule, cls, edits, note in CASES:
        top, splits, files, ret = read(os.path.join(HERE, "valid", base + ".system.moonlet"))
        edits = dict(edits)
        ch = []
        for a, b in edits.pop("topology", []):
            if a not in top:
                raise SystemExit(f"{name}: '{a}' not in the topology")
            top, ch = top.replace(a, b), ["topology"]
        ch += apply(files, edits, name)
        with open(os.path.join(out, name + ".system.moonlet"), "w", encoding="utf-8") as f:
            f.write(text(top, splits, files, ret))
        rows.append("\t".join([name, base, " ".join(ch), rule, cls, re.sub(r"\s+", " ", note)]))
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{len(CASES)} cases: " + " ".join(f"{k} {sum(c[3] == k for c in CASES)}" for k in "TLVU"))


main()
