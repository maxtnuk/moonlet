"""What Python shows of an exception, besides its message."""

import inspect
import re
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from models import mlp

import moonlet
from moonlet._instead import regrouped
from moonlet._words import codes
from moonlet.errors import ModelError
from moonlet.model import Plan, UpTo, build
from moonlet.ops import flatten, unflatten
from moonlet.placement import Placement
from moonlet.topology import Topology

PACKAGE = Path(moonlet.__file__).parent
MODEL = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
NODE = Topology("chip").group("node", 2, "nvswitch")
# the text of a model that is only wrong when it is checked
WRONG = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
WRONG.__dict__["_page"] = type(MODEL._page)(MODEL._page.lines[:-1])

PLACED = Placement(MODEL, NODE, {"chip": "ffn"})
PLAN = PLACED.compile()


def turned[tok, hidden, outer, inner](x: {tok, hidden}):
    y = unflatten(x, hidden, to=(outer, inner), sizes=(2, ...))
    return flatten(y, (inner, outer), to=hidden)


CALLS = {
    "build": lambda: build(mlp, {"tok": 8}),
    "build, not a function": lambda: build(3, {}),
    "check": lambda: WRONG.check(),
    "flat": lambda: WRONG.flat(),
    "Topology": lambda: Topology("two words"),
    "Topology.of": lambda: Topology.of("`level`\n"),
    "group": lambda: NODE.group("node", 2, "ib"),
    "edges": lambda: NODE.edges([(0, 7)], "pcie"),
    "add": lambda: Topology("chip").add("nic", "nic"),
    "Placement": lambda: Placement(MODEL, NODE, {"chip": "fnn"}),
    "Placement, no group": lambda: Placement(MODEL, Topology("chip")),
    "|": lambda: PLACED | {"chip": "fnn"},
    "on": lambda: PLACED.on(Topology("gpu").group("box", 2, "pcie")),
    "compile": lambda: Placement(build(turned, {"tok": 8, "hidden": 4}), NODE, {"chip": "hidden"}).compile(),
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
    assert Placement.compile.__doc__.startswith("Makes a program")
    assert [*inspect.signature(Placement.compile).parameters] == ["self", "compare"]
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
    assert "there is a `chip` already" in said.stderr


HEADS = [("tok", 5), ("head", 2), ("hd", 4)]
LEAVE_OUT = "leave it out if the next step sums over `head` and `hd`: `dot(y, …, over=(head, hd))` does that at once"


@pytest.mark.parametrize(
    "axes, shape, says",
    [
        (HEADS, [5, 8], LEAVE_OUT),
        (HEADS, [5, -1], LEAVE_OUT),
        (HEADS, [40], "leave it out if the next step sums over `tok` and `head` and `hd`: "),
        ([("tok", 5), ("hidden", 8)], [5, 2, 4], "write `unflatten(y, hidden, to=(…, …), sizes=(2, 4))`, "),
        ([("tok", 5), ("hidden", 8)], [5, 2, -1], "write `unflatten(y, hidden, to=(…, …), sizes=(2, 4))`, "),
        # the same shape, two groups, axes that are cut in between, too many cells, an axis of 1, and nothing that -1 could be
        (HEADS, [5, 2, 4], None),
        ([("a", 2), ("b", 3), ("c", 4)], [6, 2, 2], None),
        ([("a", 4), ("b", 6)], [6, 4], None),
        (HEADS, [5, 9], None),
        (HEADS, [5, 1, 8], None),
        (HEADS, [5, 8, 1], None),
        (HEADS, [3, -1], None),
        (HEADS, [0, -1], None),
        ([], [], None),
    ],
)
def test_a_reshape_in_the_names_of_its_axes(axes, shape, says):
    help = regrouped("y", axes, shape)
    assert help[0].startswith(says) if says else help == ()


def in_a_tuple[tok, head, hd](x: {tok, head, hd}):
    return x.reshape((5, 8))


def with_view[tok, head, hd](x: {tok, head, hd}):
    return (x * 2).view(5, -1)


def with_a_setting[tok, head, hd](x: {tok, head, hd}, n: int = 8):
    return x.reshape(5, n)


def without_a_group[tok, head, hd](x: {tok, head, hd}):
    return x.reshape(8)


@pytest.mark.parametrize(
    "model, tok, says",
    [
        (in_a_tuple, 5, "has no `reshape`\n.*\n.*\n  help: leave it out if .*: `dot(x, …, over=(head, hd))`"),
        (with_view, 5, "has no `view`\n.*\n.*\n  help: leave it out if .*: `dot(x, …, over=(head, hd))`"),
        (with_a_setting, 5, "has no `reshape`\n.*\n.*\n  help: write `flatten(x, (a, b), to=c)`"),
        # nothing is known of the size of tok
        (without_a_group, UpTo(5), "has no `reshape`\n.*\n.*\n  help: write `flatten(x, (a, b), to=c)`"),
    ],
)
def test_what_is_known_of_a_reshape(model, tok, says):
    with pytest.raises(ModelError, match=re.escape(says).replace(r"\.\*", ".*").replace("\\\n", "\n")):
        build(model, {"tok": tok, "head": 2, "hd": 4})


def test_names_in_a_sentence():
    assert codes(["tok", 2], " and ") == "`tok` and `2`" and codes([]) == ""
