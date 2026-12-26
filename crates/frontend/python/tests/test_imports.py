"""A model says what it is made of: only import statements at the top of a file count."""

import pytest

import moonlet
from moonlet.errors import ModelError
from moonlet.model import build

HEAD = "import importlib\nimport types\nimport moonlet\nfrom moonlet.ops import dot, silu\nfrom moonlet.weights import Params\n"
MODEL = "def f[tok](x: {tok}):\n    return silu(x)\n"


@pytest.mark.parametrize(
    "lines, says",
    {
        "in the function": ("def f[tok](x: {tok}):\n    import moonlet.ops as o\n    return o.silu(x)\n", "import cannot be used inside"),
        "import_module": (
            "def f[tok](x: {tok}):\n    return importlib.import_module('moonlet.ops').silu(x)\n",
            "importlib.import_module cannot be called",
        ),
        "__import__": ("def f[tok](x: {tok}):\n    return __import__('moonlet.ops').ops.silu(x)\n", "__import__ cannot be called"),
        "a module": (
            "m = importlib.import_module('moonlet.ops')\ndef f[tok](x: {tok}):\n    return m.silu(x)\n",
            "m comes from an import that",
        ),
        "a function": ("silu = __import__('moonlet.ops').ops.silu\n" + MODEL, "silu comes from an import that"),
        "in two steps": (
            "m = importlib.import_module('moonlet.ops')\ns = m.silu\n" + MODEL.replace("silu", "s"),
            "s comes from an import that",
        ),
        "in try": (
            "try:\n    silu = importlib.import_module('moonlet.ops').silu\nexcept ImportError:\n    pass\n" + MODEL,
            "silu comes from an",
        ),
        "in a helper": (
            "def get(n):\n    return importlib.import_module(n)\nm = get('moonlet.ops')\ndef f[tok](x: {tok}):\n    return m.silu(x)\n",
            "m comes from an import that",
        ),
        "a module made by hand": (
            "m = types.ModuleType('m')\nm.silu = silu\ndef f[tok](x: {tok}):\n    return m.silu(x)\n",
            "m comes from an import that",
        ),
        "inside of a module": (
            "moonlet.extra = types.ModuleType('extra')\nmoonlet.extra.silu = silu\ndef f[tok](x: {tok}):\n    return moonlet.extra.silu(x)\n",
            "the module moonlet.extra was made by a program",
        ),
        "a class": (
            "Mlp = importlib.import_module('moonlet.layers').Mlp\ndef f[tok, ffn](x: {tok}, p: Mlp[tok, ffn]):\n    return dot(x, p.up, over=tok)\n",
            "Mlp comes from an import that",
        ),
    }.values(),
)
def test_refused(written, monkeypatch, lines, says):
    monkeypatch.setattr(moonlet, "extra", None, raising=False)
    _, m = written("dynamic", HEAD + lines)
    with pytest.raises(ModelError) as e:
        build(m.f, {"tok": 2, "ffn": 3} if "ffn" in lines else {"tok": 2})
    (p,) = e.value.problems
    assert says in p.message
    assert p.place.file.endswith("dynamic.py")
    assert "at the top of the file" in p.help[0]


@pytest.mark.parametrize(
    "lines",
    [
        "from moonlet.ops import *\n" + MODEL,
        "import moonlet.ops as o\ndef f[tok](x: {tok}):\n    return o.silu(x)\n",
        "o = moonlet.ops\ndef f[tok](x: {tok}):\n    return o.silu(x)\n",
        "act = silu\n" + MODEL.replace("silu", "act"),
        "try:\n    from nowhere import silu\nexcept ImportError:\n    from moonlet.ops import silu\n" + MODEL,
        "act = {'silu': silu}.get('silu')\n" + MODEL.replace("silu", "act"),
        # it is not used in the model
        "other = importlib.import_module('json')\n" + MODEL,
        # the last line counts
        "silu = importlib.import_module('moonlet.ops').silu\nfrom moonlet.ops import silu\n" + MODEL,
        "N = int('2')\ndef f[tok](x: {tok}):\n    for i in range(N):\n        x = silu(x)\n    return x\n",
    ],
)
def test_allowed(written, lines):
    _, m = written("static", HEAD + lines)
    assert "silu(x)" in build(m.f, {"tok": 2}).text


FIRST = "from moonlet.model import build; from moonlet.placement import Placement, compile; from moonlet.topology import Topology"


@pytest.mark.parametrize(
    ("name", "says"),
    [
        ("Placement", f"Placement is not in moonlet itself, but in moonlet.placement\n  help: write {FIRST}"),
        ("softmax", "softmax is not in moonlet itself, but in moonlet.ops\n  help: from moonlet.ops import softmax"),
        ("nothing", "cannot import name 'nothing' from 'moonlet'"),
        # what a module only imports itself
        ("ast", "cannot import name 'ast' from 'moonlet'"),
    ],
)
def test_a_name_that_a_module_has(name, says):
    with pytest.raises(ImportError) as e:
        exec(f"from moonlet import {name}", {})
    assert str(e.value).startswith(says)
    assert not hasattr(moonlet, name)


def test_the_first_imports_can_be_pasted():
    exec(FIRST, {})
