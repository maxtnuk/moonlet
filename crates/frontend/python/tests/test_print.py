"""What `print` says of a plan."""

from dataclasses import replace
from pathlib import Path

import pytest

from moonlet.dtypes import bf16, f32, i32
from moonlet.errors import Problem
from moonlet.model import Model, Plan, UpTo
from moonlet.ops import convert, dot, silu, softmax, take
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.weights import Params, Stack

ROOT = Path(__file__).parents[4]
CORPUS = ROOT / "crates/moonlet/tests/corpus"
SIZES = {"batch": 4, "tok": 8, "layer": 2, "hidden": 4, "ffn": 16}


def small[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


class Layer[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[layer, hidden, ffn](Params):
    layers: Stack[layer, Layer[hidden, ffn]]


def one[batch, tok, hidden, ffn](x: {batch, tok, hidden}, q: Layer[hidden, ffn]):
    down = dot(silu(dot(x, q.up, over=hidden)), q.down, over=ffn)
    return x + down


def net[batch, tok, layer, hidden, ffn](x: {batch, tok, hidden}, p: Net[layer, hidden, ffn]):
    for q in p.layers:
        x = one(x, q)
    return x


def chips(*counts: int) -> Topology:
    """Two in a node and three nodes for `chips(2, 3)`."""
    all = Topology("chip")
    for name, n in zip(("node", "rack", "cluster"), counts, strict=False):
        all = all.group(name, n, f"{name}_link")
    return all


def plan(model, sizes, devices, **lines) -> Plan:
    return Placement(Model(model, sizes), devices, lines).compile()


@pytest.mark.parametrize(("n", "piece"), [(2, 8), (4, 4)])
def test_all_do_the_same(n, piece):
    p = plan(small, {"tok": 8, "hidden": 4, "ffn": 16}, chips(n), chip="ffn")
    assert (
        f"{p}\n"
        == f"""\
{n} chips, all do the same
  each has   x: tok 8, hidden 4, f32
             up: hidden 4, ffn {piece} of 16, f32
             down: ffn {piece} of 16, hidden 4, f32
  computes   dot, silu, dot
  sends      all_reduce of small, 128 bytes
"""
    )
    assert repr(p) == f"<Plan: {n} chips, 4 steps>"


@pytest.mark.parametrize(("tok", "said"), [(8, "4 of 8"), (7, "at most 4 of 7"), (UpTo(7), "up to 4 of 7")])
def test_a_size_that_does_not_come_out_even(tok, said):
    p = plan(small, {"tok": tok, "hidden": 4, "ffn": 16}, chips(2), chip="tok")
    assert f"  each has   x: tok {said}, hidden 4, f32\n" in f"{p}\n"


def test_a_device_alone():
    p = plan(small, {"tok": 8, "hidden": 4, "ffn": 16}, chips(1))
    assert str(p).splitlines()[:2] == ["1 chip", "  has        x: tok 8, hidden 4, f32"]
    assert "sends" not in str(p)


def test_layers_on_other_devices():
    assert (
        f"{plan(net, SIZES, chips(2, 2, 2), rack='layer', node='batch', chip='ffn')}\n"
        == """\
8 chips: 2 racks of 2 nodes of 2, not all do the same
chips 0-3 (rack 0)
  each has   x: batch 2 of 4, tok 8, hidden 4, f32
             p.layers.up, layer 0 of 2: hidden 4, ffn 8 of 16, f32
             p.layers.down, layer 0 of 2: ffn 8 of 16, hidden 4, f32
  computes   dot, silu, dot, add
  sends      all_reduce of the dot with p.layers.down over node_link, 256 bytes
             one over cluster_link, 256 bytes
chips 4-7 (rack 1)
  each has   p.layers.up, layer 1 of 2: hidden 4, ffn 8 of 16, f32
             p.layers.down, layer 1 of 2: ffn 8 of 16, hidden 4, f32
  receives   one over cluster_link, 256 bytes
  computes   dot, silu, dot, add
  sends      all_reduce of the dot with p.layers.down over node_link, 256 bytes
             all_gather of net over rack_link, 512 bytes
"""
    )


def test_many_layers_are_counted():
    p = plan(net, SIZES | {"layer": 30}, chips(2), chip="ffn")
    assert (
        f"{p}\n"
        == """\
2 chips, all do the same
  each has   x: batch 4, tok 8, hidden 4, f32
             p.layers.up, layers 0-29: hidden 4, ffn 8 of 16, f32
             p.layers.down, layers 0-29: ffn 8 of 16, hidden 4, f32
  computes   dot ×60, silu ×30, add ×30
  sends      all_reduce ×30 of the dot with p.layers.down, 512 bytes each
"""
    )


def test_groups_with_as_much_to_do_are_one():
    p = plan(net, SIZES | {"layer": 6}, chips(2, 6), node="layer", chip="ffn")
    heads = [line for line in str(p).splitlines() if not line.startswith(" ")]
    assert heads == [
        "12 chips: 6 nodes of 2, not all do the same",
        "chips 0 1 (node 0)",
        "chips 2-9 (4 groups, each with values of its own)",
        "chips 10 11 (node 5)",
    ]
    assert [line.split(": ")[0].split(", ", 1)[1] for line in str(p).splitlines() if "p.layers.up" in line] == [
        "layer 0 of 6",
        "layers 1-4 of 6, 1 in each group",
        "layer 5 of 6",
    ]


def some_layers[batch, tok, layer, hidden, ffn](x: {batch, tok, hidden}, p: Net[layer, hidden, ffn], *, these: tuple[int, ...]):
    for i in these:
        x = one(x, p.layers[i])
    return x


@pytest.mark.parametrize(
    ("these", "said"),
    [
        ((1,), "layer 1"),
        ((0, 2, 5), "layers 0 2 5"),
        ((2, 3, 4), "layers 2-4"),
        ((0, 2, 4, 6, 8), "5 layers"),
    ],
)
def test_layers_that_do_not_follow_each_other(these, said):
    p = Placement(Model(some_layers, SIZES | {"layer": 9}, these=these), chips(2), {"chip": "ffn"}).compile()
    assert f"  p.layers.up, {said}: hidden 4, ffn 8 of 16, f32\n" in str(p)


@pytest.mark.parametrize(
    ("first", "second", "does", "said"),
    [
        ("w@0", "w@1", "exp", ["w, layer 0 of 2: h 4, f32", "w, layer 1 of 2: h 4, f32"]),
        # the model has more layers than the two of the plan, so "layer 2 of 2" would be wrong
        ("w@2", "w@3", "exp", ["w, layer 2: h 4, f32", "w, layer 3: h 4, f32"]),
        ("w@2", "w@3", "silu", ["w, layers 2 3, 1 in each group: h 4, f32"]),
        ("a", "b", "silu", ["a: h 4, f32", "b: h 4, f32"]),
    ],
)
def test_what_two_nodes_have(first, second, does, said):
    p = Plan(f"""\
topology
  level chip device
  level node = chip × 2  nvswitch
  level rack = node × 2  ib

program
  chip:ld1: load {first} ← ext → {first} : {{h:4}} f32 ^chip @node:0
  chip:ld2: load {second} ← ext → {second} : {{h:4}} f32 ^chip @node:1
  chip:e1: silu {first}[h] → c : {{h:4}} f32 ^chip @node:0  after(chip:ld1)
  chip:e2: {does} {second}[h] → d : {{h:4}} f32 ^chip @node:1  after(chip:ld2)
  return c, d
""")
    assert [line.removeprefix("  each has").strip() for line in str(p).splitlines() if "each has" in line] == said


class Block[inner, hidden, ffn](Params):
    parts: Stack[inner, Layer[hidden, ffn]]


class Deep[layer, inner, hidden, ffn](Params):
    blocks: Stack[layer, Block[inner, hidden, ffn]]


def block[batch, tok, inner, hidden, ffn](x: {batch, tok, hidden}, p: Block[inner, hidden, ffn]) -> {batch, tok, hidden}:
    for q in p.parts:
        x = one(x, q)
    return x


def deep[batch, tok, layer, inner, hidden, ffn](x: {batch, tok, hidden}, p: Deep[layer, inner, hidden, ffn]):
    for q in p.blocks:
        x = block(x, q)
    return x


def test_layers_in_layers():
    p = plan(deep, SIZES | {"layer": 4, "inner": 2}, chips(2, 2), node="layer", chip="ffn")
    assert [line.strip() for line in str(p).splitlines() if ".up_l1" in line] == [
        "p.blocks.parts.up_l1, layers 0 1 of 4: hidden 4, ffn 8 of 16, f32",
        "p.blocks.parts.up_l1, layers 2 3 of 4: hidden 4, ffn 8 of 16, f32",
    ]


def many[tok, hidden](a: {tok, hidden}, b: {hidden}, c: {hidden}, d: {hidden}, e: {hidden}, f: {hidden}, g: {tok}, h: {tok, hidden}):
    return a * b * c * d * e * f * g + h


def test_the_largest_come_first_if_there_are_many():
    said = str(plan(many, {"tok": 8, "hidden": 4}, chips(2))).splitlines()
    assert said[1:4] == ["  each has   a: tok 8, hidden 4, f32", "             h: tok 8, hidden 4, f32", "             g: tok 8, f32"]
    assert said[7] == "             and 2 more"


def small_x[tok, hidden, ffn](
    x: {tok, hidden},
    a: {hidden, ffn},
    b: {hidden, ffn},
    c: {hidden, ffn},
    d: {hidden, ffn},
    e: {hidden, ffn},
    f: {hidden, ffn},
    g: {hidden, ffn},
) -> {tok, ffn}:
    return dot(x, a * b * c * d * e * f * g, over=hidden)


def test_the_only_input_that_is_divided_along_an_axis_is_there():
    said = str(plan(small_x, {"tok": 4, "hidden": 4, "ffn": 64}, chips(2, 2), node="tok", chip="ffn")).splitlines()
    assert said[1].strip() == "each has   a: hidden 4, ffn 32 of 64, f32"
    assert said[6:8] == ["             x: tok 2 of 4, hidden 4, f32", "             and 2 more"]


def typed[tok, vocab, hidden](ids: {tok} @ i32, table: {vocab, hidden} @ bf16, w: {hidden}, s: {}) -> {tok, hidden}:
    return convert(take(table, ids, over=vocab), to=f32) * w * s


def test_every_input_has_its_type():
    p = plan(typed, {"tok": 8, "vocab": 10, "hidden": 4}, chips(2), chip="vocab")
    assert str(p).splitlines()[1:5] == [
        "  each has   ids: tok 8, i32",
        "             table: vocab 5 of 10, hidden 4, bf16",
        "             w: hidden 4, f32",
        "             s: one number, f32",
    ]


def test_a_size_that_is_open():
    p = plan(small, {"tok": UpTo(8), "hidden": 4, "ffn": 16}, chips(2), chip="ffn")
    assert "  each has   x: tok up to 8, hidden 4, f32" in str(p) and "all_reduce of small, at most 128 bytes" in str(p)


def scores[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return x + softmax(x, over=hidden)


def test_what_is_gathered_has_a_line():
    p = plan(scores, {"tok": 8, "hidden": 6}, chips(2), chip="hidden")
    [gathered] = p.gathers
    assert str(p).splitlines()[-1] == str(gathered).splitlines()[0]


def test_a_warning_has_a_line():
    p = plan(small, {"tok": 8, "hidden": 4, "ffn": 16}, chips(2))
    noted = replace(p, warnings=(Problem("nobody reads y", help=("leave it out",), warning=True),))
    assert str(noted) == f"{p}\nwarning: nobody reads y"


def test_programs_with_names():
    assert (
        f"{Plan.of(ROOT / 'examples/prep-2-chips.system.moonlet')}\n"
        == """\
1 cpu, 2 chips, not all do the same
chips 0 1
  each has   W: hidden 2 of 4, ffn 16, f64
  receives   x, 128 bytes
  computes   dot
  sends      all_reduce of y, 1024 bytes
cpu 2
  has        raw: tok 8, feat 6, f64
             P: feat 6, hidden 4, f64
  computes   dot
  sends      x, 256 bytes
"""
    )


def test_every_round_of_a_loop_counts():
    p = Plan.of(CORPUS / "pieces/nested.system.moonlet")
    assert "  computes   dot ×32, silu ×8, mul ×4\n" in str(p)


@pytest.mark.parametrize(
    ("file", "says"),
    [
        ("examples/matmul-2-chips-broken.system.moonlet", ["2 chips", "  no summary: line 8: OP2: `matmul` of these inputs gives "]),
        ("examples/scatter-4-chips.system.moonlet", ["4 chips", "  no summary: line 7: SPEC defines no state rule for scatter"]),
        (
            "examples/nvfp4/systems/scales-cut.system.moonlet",
            [
                "a plan",
                "  no summary: line 7: unknown element type `nvfp4`",
                "    help: write one of these. Another one has to be registered",
            ],
        ),
    ],
)
def test_a_print_never_fails(file, says):
    p = Plan((ROOT / file).read_text(encoding="utf-8"))
    said = str(p).splitlines()
    assert said[0] == says[0] and all(a.startswith(b) for a, b in zip(said, says, strict=True))
    assert repr(p).startswith("<Plan")
