"""The pairs of operations.md: every function in a PyTorch block is compared with the one of the same name in the model file below it.

    python pairs.py <operations.md> <moonlet> [function …]

It ends with 1 if one differs, or has no partner. The numbers of an `i32` input are different ones from 0 to 3.
"""

import argparse
import contextlib
import io
import math
import re
import sys
import tempfile
from pathlib import Path

page = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(page.parent / "scripts"))

import torch
import torch.nn.functional as F
from check import PART, Model, Run, Stop, assign, compare
from names import Table


def numbers(axes, kind):
    shape = [int(size.lstrip(".")) for _, size in axes]
    if kind == "i32":
        rows = math.prod(shape[:-1])
        return torch.stack([torch.randperm(4)[: shape[-1]] for _ in range(rows)]).reshape(shape)
    return torch.randn(shape)


def whole(inputs):
    """What `repeat` reads in parts, x_l0 and x_l1, is one tensor for PyTorch."""
    all_ = {}
    for name, (axes, kind) in inputs.items():
        if m := re.search(PART, name):
            all_[name[: m.start()]] = ([("part", str(int(m[1]) + 1)), *axes], kind)
        else:
            all_[name] = (axes, kind)
    return all_


def pair(f, name, text, folder):
    (file := folder / "pair.logical.moonlet").write_text(text)
    work = Path(tempfile.mkdtemp(dir=folder))
    options = argparse.Namespace(moonlet=sys.argv[2], device_program=[], model=file, function=name)
    with contextlib.redirect_stdout(io.StringIO()):  # the warnings
        model = Model(options, work)
    for seed in range(3):
        run = Run(lambda: (f, tuple(numbers(*of) for of in whole(model.inputs).values())), seed)
        names = {a: b for a, b in zip([own[0] for own, _ in run.given], whole(model.inputs), strict=True) if a != b}
        lines, same = compare(model, run, model.run(assign(model, run, Table(names))[0]), [])
        # the page says that the order of the axes can differ
        unproven = [n for n in model.open if "has the axes in the order" not in n]
        if not same or unproven or len(run.results) != len(model.returns):
            raise Stop("; ".join(lines + unproven) + f" ({len(run.results)} results in PyTorch)")


def pairs(only=()):
    """Every function in PyTorch, its name, and the model file with the function of the same name."""
    blocks = re.findall(r"^```(python|text)\n(.*?)^```$", page.read_text(), re.MULTILINE | re.DOTALL)
    for (kind, code), (after, text) in zip(blocks, blocks[1:]):
        if kind == "python" and after == "text":
            space = {"torch": torch, "F": F, "math": math}
            exec(compile(code, page.name, "exec"), space)
            for name in re.findall(r"^def ([a-z]\w*)", code, re.MULTILINE):
                if not only or name in only:
                    yield space[name], name, text


def main():
    wrong, count = 0, 0
    with tempfile.TemporaryDirectory(prefix="moonlet-pairs-") as folder:
        for f, name, text in pairs(sys.argv[3:]):
            count += 1
            try:
                pair(f, name, text, Path(folder))
            except Stop as e:
                wrong += 1
                print(f"{name}: {e}")
    print(f"{count - wrong} of {count} pairs are the same")
    return 1 if wrong or not count else 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    sys.exit(main())
