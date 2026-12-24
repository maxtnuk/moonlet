"""What `moonlet follow` says of the pairs in operations.md, which have the same values. PyTorch runs in this process, and the system has one device.

    python follows.py <operations.md> <moonlet> [function …]

Fails if an answer is not the one below. If it became better, take the name out of the list.
"""

import contextlib
import io
import re
import subprocess
import sys
import tempfile
import types
from argparse import Namespace
from pathlib import Path

import torch
from pairs import Model, numbers, pairs, whole

# All others are `matches`.
KNOWN = {
    "looks equal": "stack zeros abs_ square one_over rsqrt two_axes normalize at_least equal choose lower recurrence",
    "unclear": "copies sigmoid tanh softplus leaky gelu_tanh largest variance layer_norm soft logsumexp masked neighbours gather write"
    " one_hot scatter_add scatter experts flip conv conv_all cumsum cummax pool",
    "different": "fill",  # a mistake of follow: the values are the same
}


# moonlet.torch of the repository, without the compiled part that `import moonlet` needs
sys.modules["moonlet"] = package = types.ModuleType("moonlet")
package.__path__ = [str(Path(__file__).resolve().parents[4] / "crates/frontend/python/src/moonlet")]
if sys.version_info >= (3, 14):  # as the package needs
    from moonlet.torch import Log


def follow(f, name, text, folder):
    (file := folder / "pair.logical.moonlet").write_text(text)
    work = Path(tempfile.mkdtemp(dir=folder))
    with contextlib.redirect_stdout(io.StringIO()):  # the warnings
        model = Model(Namespace(moonlet=sys.argv[2], device_program=[], model=file, function=name), work)
    torch.manual_seed(0)
    args, names = [], {}
    for own, (to, (axes, kind)) in zip(f.__code__.co_varnames, whole(model.inputs).items(), strict=False):
        value = numbers(axes, kind)
        if to not in model.inputs:  # `repeat` reads parts of it, and a program has a tensor for each
            value, axes, own = list(value.unbind()), axes[1:], own + ".{n}"
            to += "" if f"{to}@0" in model.inputs else "_l{n}"
        args.append(value)
        # of two axes with the same size, the log has to say which is which
        names[own] = to + (f"[{', '.join(axis for axis, _ in axes)}]" if axes else "")
    with torch.no_grad(), Log(work / "logs", names=names) as log:
        log.call(f, *args)
    r = subprocess.run(
        [sys.argv[2], "follow", work / "one.system.moonlet", work / "logs"], capture_output=True, encoding="utf-8", check=False
    )
    return (r.stdout + r.stderr).strip()


def main():
    if sys.version_info < (3, 14):
        print("not run, moonlet.torch needs Python 3.14")
        return 0
    known = {name: answer for answer, names in KNOWN.items() for name in names.split()}
    changed, count = 0, 0
    with tempfile.TemporaryDirectory(prefix="moonlet-follows-") as folder:
        for f, name, text in pairs(sys.argv[3:]):
            count += 1
            said = follow(f, name, text, Path(folder))
            answer = re.split(r"[,\n]", said, maxsplit=1)[0]
            if answer != known.get(name, "matches") or sys.argv[3:]:
                changed += answer != known.get(name, "matches")
                print(f"{name}: {known.get(name, 'matches')} is expected, and follow says\n{said}")
    print(f"{count - changed} of {count} answers are as expected")
    return 1 if changed or not count else 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    sys.exit(main())
