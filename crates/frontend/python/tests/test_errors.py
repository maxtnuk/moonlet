"""What Python shows of an exception, besides its message."""

import inspect
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from models import mlp

import moonlet
from moonlet.errors import ModelError
from moonlet.model import Plan, build
from moonlet.ops import flatten, unflatten
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

PACKAGE = Path(moonlet.__file__).parent
MODEL = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
NODE = Topology("chip").group("node", 2, "nvswitch")
# the text of a model that is only wrong when it is checked
WRONG = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
WRONG.__dict__["_page"] = type(MODEL._page)(MODEL._page.lines[:-1])

PLACED = Placement(MODEL, NODE, {"chip": "ffn"})
PLAN = compile(PLACED)


def turned[tok, hidden, outer, inner](x: {tok, hidden}):
    y = unflatten(x, hidden, to=(outer, inner), sizes=(2, ...))
    return flatten(y, (inner, outer), to=hidden)


CALLS = {
    "build": lambda: build(mlp, {"tok": 8}),
    "build, not a function": lambda: build(3, {}),
    "check": lambda: WRONG.check(),
    "flat": lambda: WRONG.flat(),
    "Topology": lambda: Topology("two words"),
    "Topology.of": lambda: Topology.of("level\n"),
    "group": lambda: NODE.group("node", 2, "ib"),
    "edge": lambda: NODE.edge("chip[0]", "chip[7]", "pcie"),
    "element": lambda: Topology("chip").element("nic", "nic"),
    "Placement": lambda: Placement(MODEL, NODE, {"chip": "fnn"}),
    "Placement, no group": lambda: Placement(MODEL, Topology("chip")),
    "|": lambda: PLACED | {"chip": "fnn"},
    "on": lambda: PLACED.on(Topology("gpu").group("box", 2, "pcie")),
    "compile": lambda: compile(Placement(build(turned, {"tok": 8, "hidden": 4}), NODE, {"chip": "hidden"})),
    "same": lambda: PLAN.same(WRONG),
    "Plan.of": lambda: Plan.of("chip:m1: nothing\n"),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_the_traceback_ends_at_the_call(call):
    with pytest.raises(ModelError) as e:
        call()
    assert traceback.extract_tb(e.value.__traceback__)[-1].filename == __file__
    assert not e.value.__context__ or e.value.__suppress_context__


def test_the_functions_look_the_same():
    assert compile.__doc__.startswith("Makes a program")
    assert [*inspect.signature(build).parameters] == ["model", "sizes", "settings"]


def test_a_mistake_of_the_package_shows_its_lines(monkeypatch):
    def broken(*_):
        raise KeyError("here")

    monkeypatch.setattr("moonlet._native.fit", broken)
    with pytest.raises(KeyError) as e:
        Placement(MODEL, NODE, {"chip": "ffn"})
    files = [Path(f.filename) for f in traceback.extract_tb(e.value.__traceback__)]
    assert PACKAGE / "placement.py" in files
    assert files[-1] == Path(__file__)


def test_what_a_program_prints(tmp_path):
    (tmp_path / "plan.py").write_text('from moonlet.topology import Topology\n\nTopology("chip").group("chip", 2, "ib")\n')
    said = subprocess.run([sys.executable, "plan.py"], check=False, cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60)
    assert said.returncode == 1
    assert said.stderr.count('  File "') == 1
    assert "there is a chip already" in said.stderr
