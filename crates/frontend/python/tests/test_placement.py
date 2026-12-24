"""Topologies and placements as values: the texts that they make, what is said about mistakes, and changing them."""

import pickle
import re
from pathlib import Path

import pytest
from helpers import SIZES
from models import Net, mlp, step

from moonlet import _native
from moonlet.errors import ModelError
from moonlet.model import Model, build
from moonlet.ops import flatten, silu, softmax, unflatten
from moonlet.placement import Placement, compile, rows, written
from moonlet.topology import Level, Topology

COMPILE = Path(__file__).parents[3] / "compiler" / "compile"
SYSTEMS = COMPILE / "tests" / "systems"
NODE = Topology("chip", node=Level(2, "nvswitch", bw=900))
RACK = Topology("chip", node=Level(2, "nvswitch", bw=900), rack=Level(2, "ib", bw=50))


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    return x


def model_of(f) -> Model:
    return build(f, {str(a): SIZES[str(a)] for a in f.__type_params__ if str(a) in SIZES})


def said(make) -> str:
    with pytest.raises(ModelError) as e:
        make()
    return str(e.value).strip()


# ---------------- the texts ----------------


def test_the_text_of_a_topology(tmp_path):
    text = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel rack = node × 2  ib bw=50\n"
    assert str(RACK) == RACK.text == text
    RACK.save(tmp_path / "a.topo.moonlet")
    assert (tmp_path / "a.topo.moonlet").read_bytes() == text.encode()
    assert Topology.of(tmp_path / "a.topo.moonlet") == Topology.of(text) == RACK
    assert Topology.of(RACK) is RACK


@pytest.mark.parametrize(
    "level, line",
    [
        (Level(4, "wire"), "4  wire"),
        (Level(4, "wire", bw=100, shape="ring"), "4  wire bw=100  ring"),
        (Level(4, "wire", shape="full"), "4  wire  full"),
        (Level(4, "wire", bw=12.5), "4  wire bw=12.5"),
        (Level(4, "wire", bw=900.0), "4  wire bw=900"),
        (Level(4, "wire", bw=1e-7), "4  wire bw=0.0000001"),
        (Level(4, "wire", bw=12345678.0), "4  wire bw=12345678"),
        (Level(4, "wire", bw=1e16), "4  wire bw=10000000000000000"),
    ],
)
def test_the_line_of_a_level(level, line):
    assert Topology("core", board=level).text == f"level core device\nlevel board = core × {line}\n"


def test_names_that_are_arguments_or_words():
    assert Topology("self", device=Level(2, "a"), **{"class": Level(2, "b")}).text.endswith("level class = device × 2  b\n")


# The compiler compares the same files with what it makes of the whole texts.
@pytest.mark.parametrize("name", sorted(p.name.split(".")[0] for p in SYSTEMS.glob("*.system.moonlet")))
def test_the_lines_of_the_compiler_as_a_dictionary(name):
    text = (SYSTEMS / f"{name}.place.moonlet").read_text(encoding="utf-8")
    logical, topology = (SYSTEMS / f for f in re.findall(r"^# \w+: (\S+)", text, re.MULTILINE))
    (function,) = re.findall(r"^place (\w+)", text, re.MULTILINE)
    lines: dict[str, list[str]] = {}
    for line in re.findall(r"^  +([^#\n]+)", text, re.MULTILINE):
        key, value = re.fullmatch(r"([^:]*(?:→|->)(?=[^:]*$)|[^:]*(?=:)):?(.*)", line).groups()
        lines.setdefault(key, []).append(value.strip())
    given = written(function, rows(lines))
    plan, *_ = _native.compile(logical.read_text(encoding="utf-8"), topology.read_text(encoding="utf-8"), given.text, True)
    assert plan == (SYSTEMS / f"{name}.system.moonlet").read_text(encoding="utf-8")


CASES = [
    {},
    {"chip": "ffn"},
    {"node": "tok", "chip": "ffn"},
    {"node,chip": "ffn"},
    {"node": "layer (2·1)"},
    {"node": "layer", "chip": "p.layers.up.ffn, p.layers.gate.ffn, p.layers.down.ffn"},
]


@pytest.mark.parametrize("lines", CASES)
def test_the_same_plan_as_with_texts(lines, tmp_path):
    p = Placement(model_of(net), RACK, lines)
    plan = compile(p)
    text = "".join(f"  {key}: {value}\n" for key, value in lines.items())
    old, *_ = _native.compile(p.model.text, RACK.text, f"place net on G:\n{text}", True)
    assert plan.text == old
    p.save(tmp_path / "a.place.moonlet")
    again = Placement(p.model, RACK, tmp_path / "a.place.moonlet")
    assert again == p and compile(again) == plan


# ---------------- values ----------------


def test_they_are_values():
    m = model_of(mlp)
    p = Placement(m, RACK, {"node": "tok", "chip": "ffn"})
    assert p == Placement(m, RACK, {"node": ["tok"], "chip": "ffn"}) and hash(p) == hash(Placement(m, RACK, {"node": "tok", "chip": "ffn"}))
    assert p != Placement(m, RACK, {"node": "tok"}) and p != p.on(Topology("chip", node=Level(4, "ib"), rack=Level(2, "ib")))
    for value in (RACK, p):
        assert pickle.loads(pickle.dumps(value)) == value
        with pytest.raises(AttributeError):
            value.text = ""
    assert pickle.loads(pickle.dumps(p)) | {"node": []} == Placement(m, RACK, {"chip": "ffn"})
    assert eval(repr(RACK)) == RACK and eval(repr(Topology.of(RACK.text))) == RACK
    assert repr(p) == f"Placement(Model(name='mlp'), {RACK!r}, {{'node': 'tok', 'chip': 'ffn'}})"


def test_other_lines_and_other_devices():
    p = Placement(model_of(mlp), RACK, {"node": "tok", "chip": "ffn"})
    assert (p | {"chip": "hidden"}).text == "place mlp on G:\n  node: tok\n  chip: hidden\n"
    assert p.text == "place mlp on G:\n  node: tok\n  chip: ffn\n"
    assert (p | {"node": [], "chip": ["tok"]}).text == "place mlp on G:\n  chip: tok\n"
    two = Placement(model_of(mlp), RACK, {"node, chip": "ffn", "x→chip": "tok"})
    assert two | {"node ,chip": "tok", "x->chip": []} == Placement(two.model, RACK, {"node,chip": "tok"})
    assert p.shape("p.up") == "{hidden:4, ffn:16/chip}" and p.shape("x") == "{tok:8/node, hidden:4}"
    assert p.on(Topology("chip", node=Level(3, "ib"), rack=Level(2, "ib"))).shape("p.up") == "{hidden:4, ffn:16▹18/chip}"
    assert "the topology has no level node" in said(lambda: p.on(NODE))


def test_a_text_has_no_lines_to_replace():
    p = Placement(model_of(mlp), RACK, "place mlp on G:\n  node: tok\n")
    assert p.on(RACK) == p
    with pytest.raises(TypeError, match="are a text"):
        p | {"chip": "ffn"}


def test_the_shape_of_one_of_the_divided_layers():
    p = Placement(model_of(net), RACK, {"chip": "ffn"})
    assert p.shape("p.layers.up") == "{layer:3, hidden:4, ffn:16/chip}"
    assert (p | {"node": "layer"}).shape("p.layers.up") == "{hidden:4, ffn:16/chip}"
    with pytest.raises(ValueError, match=re.escape("net has no input up (did you mean p.layers.up?). It has x, p.layers.gate,")):
        p.shape("up")


# ---------------- mistakes ----------------


@pytest.mark.parametrize(
    "lines, says",
    [
        ({"chip": "fnn"}, 'there is no axis fnn in mlp\n  | "chip": "fnn"\n  |          ^^^\n  help: did you mean ffn?'),
        ({"node": "tok", "chip": ["ffn", "hiden"]}, 'there is no axis hiden in mlp\n  | "chip": "hiden"\n  |          ^^^^^\n'),
        ({"node,chp": "ffn"}, '\n  | "node,chp": "ffn"\n  |       ^^^\n  help: did you mean chip?'),
        ({"p.pu ->": "whole"}, '\n  | "p.pu ->": "whole"\n  |  ^'),
        ({"x ->": "chip: tk"}, '\n  | "x ->": "chip: tk"\n  |                ^^'),
        ({"x -> chip": "tk"}, '\n  | "x -> chip": "tk"\n  |               ^^'),
        ({"chip": "(ffn"}, '\n  | "chip": "(ffn"\n  |              ^'),
    ],
)
def test_a_mistake_in_an_entry(lines, says):
    text = said(lambda: Placement(model_of(mlp), RACK, lines))
    assert text.startswith("<placement>: ") and says in text


def heads[tok, hidden, head, hd](x: {tok, hidden}):
    return unflatten(x, hidden, to=(head, hd), sizes=(2, ...))


def test_an_axis_that_is_made_in_the_model():
    text = said(lambda: Placement(model_of(heads), NODE, {"chip": "head"}))
    assert text == (
        "<placement>: no input of heads has the axis head\n"
        '  | "chip": "head"\n'
        "  |          ^^^^\n"
        "  help: head is made from hidden, so divide hidden"
    )


def advised[tok, hidden](x: {tok, hidden}):
    y = silu(x)
    return softmax(y, over=hidden)


TRAYS = Topology("gpu", tray=Level(2, "a", bw=9), rack=Level(2, "b", bw=9), room=Level(2, "c", bw=9))


@pytest.mark.parametrize(
    "lines, keep, advice",
    [
        ({"gpu": "tok", "rack": "tok"}, {}, [("rack,gpu", "tok")]),
        ({"gpu,tray": "tok"}, {"tray,gpu": "tok"}, [("tok ->", "(gpu·tray)")]),
        ({"tok ->": "(gpu·rack)"}, {"tok ->": "(gpu·rack)"}, [("rack,gpu", "tok")]),
        ({"tok ->": "whole"}, {}, [("gpu", "tok")]),
        ({"rack": ["tok", "hidden"]}, {}, [("rack", "(tok · hidden)")]),
        ({"rack": "tok(2·6)"}, {}, [("rack", "tok")]),
        ({"time": "tok"}, {}, [("time", "tok:8")]),
    ],
)
def test_the_lines_of_a_help_can_be_copied(lines, keep, advice):
    m = build(advised, {"tok": 16, "hidden": 16})
    help = said(lambda: Placement(m, TRAYS, lines)).partition("\n  help: ")[2]
    assert all(f'"{key}": "{value}"' in help for key, value in advice) and "→" not in help and "chip" not in help
    compile(Placement(m, TRAYS, keep | dict(advice)))


def test_a_help_for_a_text_is_a_line_of_it():
    m = build(advised, {"tok": 16, "hidden": 16})
    text = said(lambda: Placement(m, TRAYS, "place advised on G:\n  gpu: tok\n  rack: tok\n"))
    assert text.endswith("\n  help: to divide it over several levels, write them in one line: rack,gpu: tok")


def test_an_entry_instead_of_a_gather():
    m, lines = build(advised, {"tok": 16, "hidden": 16}), {"tray": "hidden"}
    (g,) = compile(Placement(m, TRAYS, lines)).gathers
    assert g.line == '"y ->": "whole"' and str(g).endswith('\n  help: to write it in the placement: "y ->": "whole"')
    assert not compile(Placement(m, TRAYS, lines | {"y ->": "whole"})).gathers
    text = Placement(m, TRAYS, lines).text
    (g,) = compile(Placement(m, TRAYS, text)).gathers
    assert g.line == "y → whole" and not compile(Placement(m, TRAYS, text + f"  {g.line}\n")).gathers


def turned[tok, hidden, outer, inner](x: {tok, hidden}):
    y = unflatten(x, hidden, to=(outer, inner), sizes=(2, ...))
    return flatten(y, (inner, outer), to=hidden)


def test_the_entry_that_divides_a_computation():
    # all names are right, so only compile finds it
    p = Placement(model_of(turned), RACK, {"node": "tok", "chip": "hidden"})
    text = said(lambda: compile(p))
    assert "the placement does not fit flatten" in text and "| return flatten(y, (inner, outer), to=hidden)" in text
    assert text.endswith('\n  divided in <placement>: "chip": "hidden"')


@pytest.mark.parametrize(
    "make, entry, message",
    [
        (lambda: Topology("chip", node=Level(0, "ib")), "node=Level(0, 'ib')", "a count must be 1 or more"),
        (lambda: Topology("chip", node=Level(2, "ib"), rack=Level(2, "ib", bw=0)), "rack=Level(2, 'ib', bw=0)", ""),
        (lambda: Topology("chip", node=Level(2, "ib", bw=float("inf"))), "node=Level(2, 'ib', bw=inf)", "expected a bandwidth"),
        (lambda: Topology("chip", node=Level(2, "ib", shape="star")), "node=Level(2, 'ib', shape='star')", ""),
        (lambda: Topology("my chip"), "'my chip'", ""),
    ],
)
def test_a_mistake_in_a_level(make, entry, message):
    text = said(make)
    assert text.startswith(f"<topology>: {message}") and text.endswith(f"\n  | {entry}\n  | {'^' * len(entry)}")


def test_what_cannot_be_an_entry():
    m = model_of(mlp)
    for lines in ({"chip": "ffn # all"}, {"chip": "ffn\n  node: tok"}, {"#chip": "ffn"}, {"chip": "ffn\n"}):
        with pytest.raises(ValueError, match="one line without a comment"):
            Placement(m, RACK, lines)
    with pytest.raises(ValueError, match="one line"):
        Topology("chip", node=Level(2, "ib\nlevel rack = node × 2  ib"))
    with pytest.raises(ValueError, match="'node,chip' is there twice"):
        Placement(m, RACK, {"node,chip": "ffn", "node, chip": "tok"})
    with pytest.raises(TypeError, match="has to be a str, or a list"):
        Placement(m, RACK, {"chip": 3})
    with pytest.raises(TypeError, match="node has to be a Level"):
        Topology("chip", node=2)
    with pytest.raises(TypeError, match="a model that build made"):
        Placement(mlp, RACK)
    with pytest.raises(TypeError, match="compile needs a Placement"):
        compile(m)
