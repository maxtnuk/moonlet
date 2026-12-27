"""Topologies and placements as values: the texts that they make, what is said about mistakes, and changing them."""

import pickle
import re
import sys
import traceback
import warnings
from pathlib import Path

import pytest
from helpers import SIZES
from models import Net, mlp, step

from moonlet import _native
from moonlet.errors import ModelError, PlanWarning, shown
from moonlet.model import Model, build
from moonlet.ops import flatten, silu, softmax, unflatten
from moonlet.placement import Placement, rows, written
from moonlet.topology import Topology
from moonlet.weights import Params, Stack

COMPILE = Path(__file__).parents[3] / "compiler" / "compile"
SYSTEMS = COMPILE / "tests" / "systems"
NODE = Topology("chip").group("node", 2, "nvswitch", bw=900)
RACK = Topology("chip").group("node", 2, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    return x


def model_of(f) -> Model:
    return build(f, {str(a): SIZES[str(a)] for a in f.__type_params__ if str(a) in SIZES})


def said(make) -> str:
    with pytest.raises(ModelError) as e:
        make()
    return short(str(e.value).strip())


def short(text: str) -> str:
    """Without the folder of this file, which is shown from where the tests are started."""
    return text.replace(shown(__file__), "test_placement.py")


# ---------------- the texts ----------------


def test_the_text_of_a_topology(tmp_path):
    text = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel rack = node × 2  ib bw=50\n"
    assert str(RACK) == RACK.text == text
    RACK.save(tmp_path / "a.topo.moonlet")
    assert (tmp_path / "a.topo.moonlet").read_bytes() == text.encode()
    assert Topology.of(tmp_path / "a.topo.moonlet") == Topology.of(text) == RACK
    assert Topology.of(RACK) is RACK


@pytest.mark.parametrize(
    "more, line",
    [
        ({}, "4  wire"),
        ({"bw": 100, "shape": "ring"}, "4  wire bw=100  ring"),
        ({"shape": "full"}, "4  wire  full"),
        ({"bw": 12.5}, "4  wire bw=12.5"),
        ({"bw": 900.0}, "4  wire bw=900"),
        ({"bw": 1e-7}, "4  wire bw=0.0000001"),
        ({"bw": 12345678.0}, "4  wire bw=12345678"),
        ({"bw": 1e16}, "4  wire bw=10000000000000000"),
    ],
)
def test_the_line_of_a_group(more, line):
    t = Topology("core").group("board", 4, "wire", **more)
    assert t.text == f"level core device\nlevel board = core × {line}\n"
    assert eval(repr(t)) == t


def test_a_call_makes_another_topology():
    one = Topology("chip").group("node", 2, "ib")
    text = one.text
    two = one.group("rack", 2, "ib")
    assert one.text == text and one != two and pickle.loads(pickle.dumps(two)) == two
    assert pickle.loads(pickle.dumps(two)).edge("chip[0, 0]", "chip[1, 1]", "wire") == two.edge("chip[0,0]", "chip[ 1,1 ]", "wire")


def test_edges_and_elements():
    four = Topology("chip").group("node", 4, "pcie", bw=64)
    pairs = four.edge("chip[0]", "chip[1]", "nvlink", bw=900).edge("chip[2]", "chip[3]", "nvlink", bw=900)
    assert pairs.text == (COMPILE / "tests" / "topology" / "pairs-4.topo.moonlet").read_text(encoding="utf-8")
    assert eval(repr(pairs)) == pairs and Topology.of(four.text).edge("chip[0]", "chip[1]", "nvlink", bw=900).text in pairs.text
    p = Placement(model_of(mlp), pairs, {"chip": "ffn"})
    assert re.findall(r"  (\w+):ar\d: all_reduce \S+ (group=.*?) op", p.compile().text) == [
        ("nvlink", "group=chip[{0 1}{2 3}]"),
        ("pcie", "group=chip[{0 2}{1 3}]"),
    ]


def test_a_text_can_be_continued():
    # without a line end, and with a comment
    text = "level chip device\nlevel node = chip x 4  pcie # slow"
    more = Topology.of(text).group("rack", 2, "ib").edge("chip[n, 0]", "chip[n, 1]", "nvlink", replace="node")
    assert more.text == f"{text}\nlevel rack = node × 2  ib\nedge chip[n, 0] — chip[n, 1]  nvlink  replace node\n"
    assert eval(repr(more)) == more
    with pytest.raises(ModelError, match="before all edges"):
        Topology.of(more.text).group("room", 2, "ib")


def test_links_through_an_element_are_used():
    switched = Topology("chip").group("node", 4, "pcie", bw=64).element("sw[0..1]", "switch")
    for c in range(4):
        switched = switched.edge(f"chip[{c}]", f"sw[{c // 2}]", "nvlink", bw=900)
    text = Placement(model_of(mlp), switched, {"chip": "ffn"}).compile().text
    assert "nvlink:ar1: all_reduce mlp.p group=chip[{0 1}{2 3}]" in text


def test_an_element_that_makes_nothing_faster():
    rack = Topology("chip").group("node", 4, "pcie", bw=64).group("rack", 2, "ib", bw=50)
    cards = rack.element("nic[n, 0..1]", "nic").edge("chip[n, c]", "nic[n, c/2]", "wire", bw=64)
    assert cards.text.endswith("element nic[n, 0..1] nic\nedge chip[n, c] — nic[n, c/2]  wire bw=64\n")

    def program(t: Topology) -> str:
        return Placement(model_of(mlp), t, {"node,chip": "ffn"}).compile().text.partition("\nprogram\n")[2]

    assert program(cards) == program(rack) != ""
    with pytest.raises(ModelError, match="its links, ib, are replaced by others"):
        program(rack.edge("chip[0, c]", "chip[1, c]", "wire", replace="rack"))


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
    plan = p.compile()
    text = "".join(f"  {key}: {value}\n" for key, value in lines.items())
    old, *_ = _native.compile(p.model.text, RACK.text, f"place net on G:\n{text}", True)
    assert plan.text == old
    p.save(tmp_path / "a.place.moonlet")
    again = Placement(p.model, RACK, tmp_path / "a.place.moonlet")
    assert again == p and again.compile() == plan


# ---------------- values ----------------


def test_they_are_values():
    m = model_of(mlp)
    p = Placement(m, RACK, {"node": "tok", "chip": "ffn"})
    assert p == Placement(m, RACK, {"node": ["tok"], "chip": "ffn"}) and hash(p) == hash(Placement(m, RACK, {"node": "tok", "chip": "ffn"}))
    assert p != Placement(m, RACK, {"node": "tok"}) and p != p.on(Topology("chip").group("node", 4, "ib").group("rack", 2, "ib"))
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
    assert p.on(Topology("chip").group("node", 3, "ib").group("rack", 2, "ib")).shape("p.up") == "{hidden:4, ffn:16▹18/chip}"
    assert "node is the group of all 2 chips" in said(lambda: p.on(NODE))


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
    assert re.match(r"test_placement\.py:\d+: ", text) and says in text


@pytest.mark.parametrize(
    "make, shown",
    [
        (lambda m: Placement(m, RACK, {"node": "tok", "chip": "fnn"}), 'fnn"}), <\n^^^'),
        (lambda m: Placement(m, RACK, {"node, chp": "ffn"}), '"node, chp": "ffn"}), <\n^^^^^^^^^^^'),
        (lambda m: Placement(m, RACK, {"chip": r"(ffn · hiden)"}), 'r"(ffn · hiden)"}), <\n^^^^^^^^^^^^^^^^'),
        (lambda m: Placement(m, RACK, {"chip": ["tok", "(ffn · hiden)"]}), 'hiden)"]}), <\n^^^^^'),
        (lambda m: Placement(m, RACK, {"node": "tok"}) | {"chip": "(é · ffn)"}, 'é · ffn)"}, <\n^'),
    ],
    ids=["value", "spaces in a key", "raw", "list", "bar"],
)
def test_a_mistake_is_where_the_entry_is_written(make, shown):
    with pytest.raises(ModelError) as e:
        make(model_of(mlp))
    p = e.value.problems[0].place
    rest, marks = shown.split(" <\n")
    assert p.file == __file__ and not p.entry
    assert p.text[p.column - 1 :].startswith(rest) and p.end - p.column == len(marks)


def test_an_entry_that_is_there_twice_has_only_the_line_of_the_call():
    with pytest.raises(ModelError) as e:
        Placement(model_of(mlp), RACK if {"chip": "fnn"} else NODE, {"chip": "fnn"})
    p = e.value.problems[0].place
    assert p.entry and p.text == '"chip": "fnn"' and short(str(p)) == f"test_placement.py:{p.line}"


def test_code_without_a_file():
    space = {"Placement": Placement, "m": model_of(mlp), "RACK": RACK}
    text = said(lambda: eval(compile('Placement(m, RACK, {"chip": "fnn"})', "<nowhere>", "eval"), space))
    assert text.startswith('<placement>: there is no axis fnn in mlp\n  | "chip": "fnn"\n  |          ^^^')


def heads[tok, hidden, head, hd](x: {tok, hidden}):
    return unflatten(x, hidden, to=(head, hd), sizes=(2, ...))


def test_an_axis_that_is_made_in_the_model():
    line = test_an_axis_that_is_made_in_the_model.__code__.co_firstlineno + 2
    text = said(lambda: Placement(model_of(heads), NODE, {"chip": "head"}))
    assert text == (
        f"test_placement.py:{line}:68: no input of heads has the axis head\n"
        '  | text = said(lambda: Placement(model_of(heads), NODE, {"chip": "head"}))\n'
        f"  | {' ' * 63}^^^^\n"
        "  help: head is made from hidden, so divide hidden"
    )


def test_the_help_of_a_warning_names_no_axis_that_can_be_refused():
    # head and hd are made from hidden, and 3 chips cannot share the 2 entries of head
    lines = {"chip": "tok"}
    (w,) = Placement(build(heads, {"tok": 2, "hidden": 9 * 2}), Topology("chip").group("node", 3, "ib"), lines).compile().warnings
    assert w.message.startswith("tok has 2 entries for 3 chips") and w.help == ()
    (w,) = Placement(build(mlp, {"tok": 1, "hidden": 4, "ffn": 16}), Topology("chip").group("node", 4, "ib"), lines).compile().warnings
    assert w.help == ('every chip gets a piece of hidden or ffn: "chip": "hidden"',)


class Scale[hidden](Params):
    w: {hidden}


def scale[tok, hidden](x: {tok, hidden}, p: Scale[hidden]) -> {tok, hidden}:
    return x * p.w


def test_layers_called_by_their_numbers_are_not_divided():
    def by_number[tok, hidden, layer](x: {tok, hidden}, p: Stack[layer, Scale[hidden]], n: int) -> {tok, hidden}:
        for i in range(n):
            x = scale(x, p[i])
        return x

    def in_a_loop[tok, hidden, layer](x: {tok, hidden}, p: Stack[layer, Scale[hidden]]) -> {tok, hidden}:
        for q in p:
            x = scale(x, q)
        return x

    chips, sizes = Topology("chip").group("node", 2, "ib"), {"tok": 8, "hidden": 4, "layer": 2}
    (w,) = Placement(build(by_number, sizes, n=2), chips, {"chip": "layer"}).compile().warnings
    line = sys._getframe().f_lineno - 1
    assert w.message.startswith("the entries of layer are read one by one, by their numbers, so this changes nothing")
    assert (w.place.file, w.place.line) == (__file__, line) and "for q in p: x = f(x, q)" in w.help[0]
    assert Placement(build(in_a_loop, sizes), chips, {"chip": "layer"}).compile().warnings == ()


def test_a_plan_warns_where_it_is_compiled():
    p = Placement(model_of(mlp), Topology("chip").group("node", 6, "ib"), {"chip": "hidden"})
    with pytest.warns(PlanWarning) as all:
        plan = p.compile()
    line = sys._getframe().f_lineno - 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "hidden has 4 entries" in str(plan) and len(plan.warnings) == 1
    (w,) = all
    assert (w.filename, w.lineno) == (__file__, line)
    message, where, *_ = str(w.message).split("\n")
    assert message == "hidden has 4 entries for 6 chips, so 2 chips have only padding, which is in no result"
    assert short(where) == f"  in test_placement.py:{line - 2}:85"


@pytest.mark.parametrize(
    "written, call, entry",
    [
        ("plan = Placement(m, chips, {'chip': 'hidden'}).compile()", 1, 1),
        ("plan = Placement(\n    m,\n    chips,\n    {'chip': 'hidden'},\n).compile()", 5, 4),
        ("plan = (\n    Placement(m, chips, {'chip': 'hidden'})\n    .compile()\n)", 3, 2),
        ("p = Placement(m, chips, {'chip': 'hidden'})\nplan = p.compile(\n    compare=True,\n)", 2, 1),
        ("p = Placement(m, chips, {})\nplan = (p | {'chip': 'hidden'}).compile(\n    compare=True,\n)", 2, 2),
    ],
    ids=["one line", "after the last bracket", "on its own line", "several lines", "bar"],
)
def test_the_line_of_a_call_of_compile(tmp_path, written, call, entry):
    file = tmp_path / "user.py"
    file.write_text(written, encoding="utf-8")
    code = compile(written, str(file), "exec")
    warns = {"Placement": Placement, "m": model_of(mlp), "chips": Topology("chip").group("node", 3, "ib")}
    with pytest.warns(PlanWarning) as all:
        exec(code, warns)
    (w,) = all
    assert (w.filename, w.lineno) == (str(file), call)
    assert (f"  in {shown(str(file))}:{entry}:" in str(w.message)) == (entry != call)

    with pytest.raises(ModelError) as e:
        exec(code, warns | {"m": model_of(turned)})
    last = traceback.extract_tb(e.value.__traceback__)[-1]
    assert (last.filename, last.lineno) == (str(file), call)
    (divided,) = e.value.problems[0].divided
    assert (divided.file, divided.line) == (str(file), entry)


def test_a_warning_can_be_an_error_and_can_be_hidden():
    p = Placement(model_of(mlp), Topology("chip").group("node", 3, "ib"), {"chip": "hidden"})
    for filter in ({"category": PlanWarning}, {"message": "hidden has 4 entries"}):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", **filter)
            with pytest.raises(PlanWarning):
                p.compile()
        with warnings.catch_warnings(record=True) as all:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", **filter)
            assert p.compile().warnings and not all


def advised[tok, hidden](x: {tok, hidden}):
    y = silu(x)
    return softmax(y, over=hidden)


TRAYS = Topology("gpu").group("tray", 2, "a", bw=9).group("rack", 2, "b", bw=9).group("room", 2, "c", bw=9)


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
    Placement(m, TRAYS, keep | dict(advice)).compile()


def test_a_help_for_a_text_is_a_line_of_it():
    m = build(advised, {"tok": 16, "hidden": 16})
    text = said(lambda: Placement(m, TRAYS, "place advised on G:\n  gpu: tok\n  rack: tok\n"))
    assert text.endswith("\n  help: to divide it over several levels, write them in one line: rack,gpu: tok")


def test_an_entry_instead_of_a_gather():
    m, lines = build(advised, {"tok": 16, "hidden": 16}), {"tray": "hidden"}
    (g,) = Placement(m, TRAYS, lines).compile().gathers
    assert g.line == '"y ->": "whole"' and str(g).endswith('\n  help: to write it in the placement: "y ->": "whole"')
    assert not Placement(m, TRAYS, lines | {"y ->": "whole"}).compile().gathers
    text = Placement(m, TRAYS, lines).text
    (g,) = Placement(m, TRAYS, text).compile().gathers
    assert g.line == "y → whole" and not Placement(m, TRAYS, text + f"  {g.line}\n").compile().gathers


def fitted[tok, hidden](x: {tok, hidden}, y: {tok, hidden}):
    return x + y


def test_an_entry_that_sends_less():
    m, lines = build(fitted, {"tok": 16, "hidden": 16}), {"tray": ["x.tok", "y.hidden"]}
    (g,) = Placement(m, TRAYS, lines).compile().gathers
    assert g.line == '"y ->": "whole"' and g.less == '"y -> tray": "tok"'
    assert g.received == 512
    less = 'to send less: "y -> tray": "tok". Each gpu then receives 256 bytes, because all that read y take only this piece'
    assert str(g).endswith(f'\n  help: to write it in the placement: "y ->": "whole"\n  help: {less}')
    plan = Placement(m, TRAYS, lines | {"y -> tray": "tok"}).compile()
    assert not plan.gathers and "all_to_all y group=tray from=hidden to=tok" in plan.text
    text = Placement(m, TRAYS, lines).text
    (g,) = Placement(m, TRAYS, text).compile().gathers
    assert g.less == "y → tray: tok" and Placement(m, TRAYS, text + f"  {g.less}\n").compile().text == plan.text


def both_ways[tok, hidden](x: {tok, hidden}):
    a = softmax(x, over=hidden)
    return softmax(a, over=tok) + softmax(a, over=hidden)


def test_an_entry_that_does_not_send_less():
    m, lines = build(both_ways, {"tok": 16, "hidden": 16}), {"tray": "tok"}
    plan = Placement(m, TRAYS, lines | {"a -> tray": "hidden"}).compile()
    (w,) = plan.warnings
    assert w.message.startswith("a is gathered, because ") and " reads all of hidden. Each gpu receives 512 bytes " in w.message
    # the line says it already, so it is none of those that no line says
    assert "a" not in [g.value for g in plan.gathers] and "all_gather a " in plan.text
    assert not Placement(m, TRAYS, lines | {"a ->": "whole"}).compile().warnings


def turned[tok, hidden, outer, inner](x: {tok, hidden}):
    y = unflatten(x, hidden, to=(outer, inner), sizes=(2, ...))
    return flatten(y, (inner, outer), to=hidden)


def test_the_entry_that_divides_a_computation():
    # all names are right, so only compile finds it
    p = Placement(model_of(turned), RACK, {"node": "tok", "chip": "hidden"})
    text = said(lambda: p.compile())
    assert "the placement does not fit flatten" in text and "| return flatten(y, (inner, outer), to=hidden)" in text
    assert re.search(r'\n  divided in test_placement\.py:\d+: "chip": "hidden"$', text)


NODES = Topology("chip").group("node", 2, "ib")


@pytest.mark.parametrize(
    "make, message, shown",
    [
        (lambda: NODES.group("rack", 0, "ib"), "a count must be 1 or more", '.group("rack", >0<, "ib")'),
        (lambda: NODES.group("rack", 2, "ib", bw=0), "a bandwidth must be above 0", '.group("rack", 2, "ib", bw=>0<)'),
        (lambda: NODES.group("rack", 2, "ib", bw=float("inf")), "expected a bandwidth", '.group("rack", 2, "ib", bw=>Infinity<)'),
        (lambda: NODES.group("rack", 2, "ib", shape="star"), "a shape is ", '.group("rack", 2, "ib", shape=">star<")'),
        (lambda: NODES.group("rack", 2, "ib bw=3"), "'ib bw=3' is not one word", '.group("rack", 2, ">ib bw=3<")'),
        (lambda: NODES.group("node", 2, "ib"), "there is a node already", '>.group("node", 2, "ib")<'),
        (lambda: NODES.edge("chip[0]", "chip[1]", "x").group("rack", 2, "ib"), "a group comes before", '>.group("rack", 2, "ib")<'),
        (lambda: NODES.edge("chip[0]", "chip[2]", "x"), "there is no chip[2]: the last", '>.edge("chip[0]", "chip[2]", "x")<'),
        (lambda: NODES.edge("chip[n,0]", "chip[1]", "x"), "chip needs 1 number", '>.edge("chip[n, 0]", "chip[1]", "x")<'),
        (lambda: NODES.edge("chip[0]", "chip[0]", "x"), "it only joins chip[0] with itself", '>.edge("chip[0]", "chip[0]", "x")<'),
        (lambda: NODES.edge("gpu[0]", "chip[1]", "x"), "there is no gpu, only", '>.edge("gpu[0]", "chip[1]", "x")<'),
        (lambda: NODES.edge("chip[0 1]", "chip[1]", "x"), "'chip[0 1]' is not", '.edge(">chip[0 1]<", "chip[1]", "x")'),
        (lambda: NODES.edge("chip[0]", "chip[1]", "x", replace="nod"), "no level nod", None),
        (lambda: Topology("chip").edge("chip[0]", "chip[1]", "x"), "there is no group yet", '>.edge("chip[0]", "chip[1]", "x")<'),
        (lambda: Topology("my chip"), "'my chip' is not one word", 'Topology(">my chip<")'),
        (lambda: Placement(model_of(mlp), Topology("chip")), "there is no group that joins", '>Topology("chip")<'),
    ],
)
def test_a_mistake_in_a_call(make, message, shown):
    text = said(make)
    assert text.startswith(f"<topology>: {message}")
    if shown:
        before, wrong, after = re.split("[<>]", shown)
        assert f"\n  | {before}{wrong}{after}\n  | {' ' * len(before)}{'^' * len(wrong)}" in text
    else:
        assert text.endswith("\n  help: did you mean node?")


def test_what_cannot_be_an_entry():
    m = model_of(mlp)
    for lines in ({"chip": "ffn # all"}, {"chip": "ffn\n  node: tok"}, {"#chip": "ffn"}, {"chip": "ffn\n"}):
        with pytest.raises(ValueError, match="one line without a comment"):
            Placement(m, RACK, lines)
    with pytest.raises(ValueError, match="one line"):
        Topology("chip").group("node", 2, "ib\nlevel rack = node × 2  ib")
    with pytest.raises(ValueError, match="'node,chip' is there twice"):
        Placement(m, RACK, {"node,chip": "ffn", "node, chip": "tok"})
    with pytest.raises(TypeError, match="has to be a str, or a list"):
        Placement(m, RACK, {"chip": 3})
    with pytest.raises(TypeError, match="the count of node has to be an int"):
        Topology("chip").group("node", "2", "ib")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="bw has to be a number"):
        NODES.group("rack", 2, "ib", bw="50")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="a model that build made"):
        Placement(mlp, RACK)
