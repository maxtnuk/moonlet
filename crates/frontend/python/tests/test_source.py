"""Where the source of a function comes from. It has to be that of the function that is loaded."""

import subprocess
import sys

from helpers import fails
from models import Mlp

from moonlet.model import Model


def test_typed_in():
    space = {"__name__": "__main__"}
    exec("from moonlet.ops import silu\ndef f[tok](x: {tok}):\n  return silu(x)\n", space)
    fails("the function `f` has no source file", "write it in a `.py` file", f=space["f"], sizes={"tok": 2})


def test_typed_into_python():
    code = (
        "from moonlet.model import Model\nfrom moonlet.ops import silu\ndef f[tok](x: {tok}):\n  return silu(x)\n\nModel(f, {'tok': 2})\n"
    )
    r = subprocess.run([sys.executable, "-i", "-q"], input=code, capture_output=True, text=True, check=False)
    assert "the function `f` has no source file" in r.stderr


def test_lambda_and_objects():
    for f, says in [(lambda x: x, "is a `lambda`"), (3, "`Model` needs a function"), (Mlp, "`Model` needs a function")]:
        fails(says, f=f, sizes={"tok": 2})


def test_file_changed_after_import(written):
    text = "from moonlet.ops import dot, silu\nfrom moonlet.weights import Params\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return silu(x)\n"
    p, m = written("changes", text)
    Model(m.f, {"tok": 2})
    p.write_text(text.replace("silu(x)", "x + x  "))
    fails("the function `f` is not what", "Start Python again", f=m.f, sizes={"tok": 2})
    p.write_text(text.replace("w:", "v:"))
    fails("the class `P` is not what", f=m.f, sizes={"tok": 2})
    p.write_text("(" + text)
    fails("is not valid Python now", f=m.f, sizes={"tok": 2})
    p.write_text("# a line more\n" + text)
    fails("is not what", f=m.f, sizes={"tok": 2})
    p.unlink()
    fails("cannot be read", f=m.f, sizes={"tok": 2})


def test_annotations_kept_as_text(written):
    text = "from __future__ import annotations\nfrom moonlet.ops import dot\nfrom moonlet.weights import Params\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return x * p.w\n"
    p, m = written("future", text)
    assert "return x * p.w" in Model(m.f, {"tok": 2}).text
    p.write_text(text.replace("    w: {tok}", "    v: {tok}"))
    fails("the class `P` is not what", f=m.f, sizes={"tok": 2})
