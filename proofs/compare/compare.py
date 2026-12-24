"""Asks `check` of the proofs and `moonlet check` about the same random programs. compare.sh starts it."""

import collections
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from programs import Program

# Lean has no such rules, and these programs can break them. RT4 only repeats what LD2 says of the value that is returned
LEFT_OUT = {"DT5", "L8", "PM3", "RT4"}


def lean(folder, programs):
    (folder / "numbers").write_text("".join(p.numbers() + "\n" for p in programs))
    run = subprocess.run(
        ["lake", "env", "lean", "--run", "compare/check.lean", folder / "numbers"],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return [None if x == "ok" else int(x) for x in run.stdout.split()]


def rust(folder, programs):
    """For each program its violations: rule, line and the whole message."""
    refs = []
    for i, p in enumerate(programs):
        text, names = p.text()
        (folder / f"{i}.system.moonlet").write_text(text)
        refs.append({name: k for k, name in enumerate(names)})
    found = {}
    for start in range(0, len(programs), 2000):  # a command line cannot name any number of files
        files = [f"{i}.system.moonlet" for i in range(start, min(start + 2000, len(programs)))]
        # it ends with 1, because some programs are wrong
        run = subprocess.run([os.environ["MOONLET"], "check", *files], cwd=folder, stdout=subprocess.PIPE, text=True, check=False)
        for line in run.stdout.splitlines():
            if m := re.match(r"(\d+)\.system\.moonlet: ", line):
                found[at := int(m[1])] = []
            elif m := re.match(r"  violation F1 +(\d+)\.system", line):  # it could not be read
                found[int(m[1])] = [("F1", -1, line)]
            elif m := re.match(r"  violation (\S+) +(\S+)", line):
                found[at].append((m[1], refs[at].get(m[2], -1), line))
    return [found.get(i, [("no answer", -1, "  no answer")]) for i in range(len(programs))]


def known(program, at, first):
    """The name of a difference that proofs/README.md explains. `first` is who refuses line `at` alone."""
    line = program.lines[at]
    twice = lambda names: len(set(names)) < len(names)
    if first == "lean":
        if line.define and any(twice(names) for names in line.names.values()):
            return "Lean refuses an axis twice in one attribute (contract=k,k)"
        if any(twice([a for a, _ in axes]) for _, axes, _ in line.outs):
            return "Lean refuses an axis twice in one type"
    elif line.define:
        for over, k in line.define.new.items():
            if line.names[k] == line.names[over]:
                return "moonlet refuses a new axis with the name of the one it replaces"
            if program.size[line.names[k][0]] > program.size[line.names[over][0]]:
                return "moonlet refuses a new axis longer than the one it replaces"
    return None


def main(seed=1, number=10000):
    r = random.Random(seed)
    programs = [Program(r) for _ in range(number)]
    changed = [p for p in programs if r.random() < 0.75]
    for p in changed:
        p.change()
    with tempfile.TemporaryDirectory() as folder:
        proved, checked = lean(Path(folder), programs), rust(Path(folder), programs)
    if len(proved) != number:
        sys.exit(f"Lean gave {len(proved)} answers for {number} programs")
    accepted, rules, differ, wrong = 0, collections.Counter(), collections.Counter(), []
    for i, (p, a, found) in enumerate(zip(programs, proved, checked)):
        found = [f for f in found if f[0] not in LEFT_OUT]
        b = min((at for _, at, _ in found), default=None)
        if a == b:
            accepted += a is None
            rules.update({rule for rule, at, _ in found if at == b})
            continue
        # the one that stops first says more than the other one
        first, at = ("lean", a) if b is None or a is not None and a < b else ("moonlet", b)
        why = known(p, at, first) if at >= 0 else None
        if why and (first == "lean" or all(rule == "OP1" for rule, line, _ in found if line == at)):
            differ[why] += 1
        else:
            wrong.append((i, a, found))
    print(
        f"seed {seed}: {number} programs, {len(changed)} of them with a change; {accepted} accepted by both, {number - accepted - differ.total() - len(wrong)} refused at the same line by both"
    )
    print("refused by:", ", ".join(f"{rule} {n}" for rule, n in sorted(rules.items())))
    print("differences that README.md explains:", *(f"  {n} {why}" for why, n in sorted(differ.items())), sep="\n")
    for i, a, found in wrong[:3]:
        text, names = programs[i].text()
        print(
            f"\nDIFFERENT, program {i}:\n{text}Lean: {'accepted' if a is None else 'refuses ' + names[a]}\nmoonlet check:",
            *([f[2] for f in found] or ["  accepted"]),
            sep="\n",
        )
    if wrong:
        sys.exit(f"\n{len(wrong)} programs are judged differently, and README.md does not say why")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
