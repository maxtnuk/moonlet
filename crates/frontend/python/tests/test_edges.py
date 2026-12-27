"""What `Topology.edges` and `Topology.add` make of numbers and tuples, and what they say about wrong ones."""

import pickle
import re

import numpy as np
import pytest

from moonlet.errors import ModelError
from moonlet.topology import Topology

ONE = Topology("chip").group("node", 4, "pcie", bw=64)
RACK = Topology("chip").group("node", 2, "pcie").group("rack", 2, "ib")
POD = RACK.group("pod", 3, "eth")
SWITCHES = ONE.add("sw", "switch", count=2)
CARDS = RACK.add("nic", "nic", count=2, per="node")
# node 0 of each rack has 2 chips, and node 1 has 3
UNEVEN = Topology.of("level chip device\nlevel node = chip × 2  a\nlevel rack = node × 2  b\nlevel node[1] = chip × 3  a\n")


def added(t: Topology, before: Topology) -> list[str]:
    assert t.text.startswith(before.text) and eval(repr(t)) == t and pickle.loads(pickle.dumps(t)) == t
    return t.text.removeprefix(before.text).splitlines()


@pytest.mark.parametrize(
    "on, pairs, lines",
    [
        (ONE, [(0, 1), (3, 2)], ["chip[0] — chip[1]", "chip[3] — chip[2]"]),
        (ONE, ((c, c + 1) for c in range(2)), ["chip[0] — chip[1]", "chip[1] — chip[2]"]),
        (ONE, [((0,), np.int64(3))], ["chip[0] — chip[3]"]),
        (RACK, [((1, 0), (1, 1))], ["chip[1, 0] — chip[1, 1]"]),
        (RACK, [((..., 0), (..., 1))], ["chip[n, 0] — chip[n, 1]"]),
        # `...` is no number at all if there is only one group, so the same edges fit a machine with one node
        (ONE, [((..., 0), (..., 1))], ["chip[0] — chip[1]"]),
        # a letter is only a node, so the groups around it are written one by one
        (RACK.group("pod", 2, "eth"), [((..., 0), (..., 1))], ["chip[0, n, 0] — chip[0, n, 1]", "chip[1, n, 0] — chip[1, n, 1]"]),
        (SWITCHES, [(c, ("sw", c // 2)) for c in (1, 2)], ["chip[1] — sw[0]", "chip[2] — sw[1]"]),
        (CARDS, [((..., 1), ("nic", ..., 0)), (("nic", 0, 0), ("nic", 1, 0))], ["chip[n, 1] — nic[n, 0]", "nic[0, 0] — nic[1, 0]"]),
        (
            RACK.add("cpu", "device", per="node"),
            [((..., 0), ("cpu", ...)), ((0, 1), ("cpu", 1))],
            ["chip[n, 0] — cpu[n]", "chip[0, 1] — cpu[1]"],
        ),
        (RACK.add("cpu", "device"), [((..., 0), "cpu"), ((0, 1), ("cpu",))], ["chip[n, 0] — cpu[0]", "chip[0, 1] — cpu[0]"]),
        (RACK.add("nic", "nic", per="chip"), [((...,), ("nic", ...))], ["chip[n, c] — nic[n, c]"]),
        # both begin with the same rack, also if one has no node
        (POD.add("sw", "s", per="rack"), [((..., 1, 0), ("sw", ...))], [f"chip[{r}, 1, 0] — sw[{r}]" for r in range(3)]),
        # only node 1 has a third chip
        (UNEVEN, [((..., 2), (..., 0))], ["chip[n, 2] — chip[n, 0]"]),
        # rack 1 has only node 0, so nothing is joined there
        (
            Topology.of(f"{POD.text}level rack[1] = node × 1  ib\n"),
            [((..., 1, 0), (..., 1, 1))],
            ["chip[0, 1, 0] — chip[0, 1, 1]", "chip[2, 1, 0] — chip[2, 1, 1]"],
        ),
        (Topology.of(CARDS.text), [((..., 1), ("nic", ..., 0))], ["chip[n, 1] — nic[n, 0]"]),
        (Topology.of(RACK.text + "element x[0..1, 0..1] y\n"), [((0, 0), ("x", 1, 0))], ["chip[0, 0] — x[1, 0]"]),
        (RACK, [((0, 1), ("sw.node", 0))], ["chip[0, 1] — sw.node[0]"]),
    ],
)
def test_the_lines_of_edges(on, pairs, lines):
    assert added(on.edges(pairs, "nvlink", bw=900), on) == [f"edge {l}  nvlink bw=900" for l in lines]


@pytest.mark.parametrize(
    "on, more, lines",
    [
        (RACK, {}, ["x[0]"]),
        (RACK, {"count": 1}, ["x[0]"]),
        (RACK, {"count": 3}, ["x[0..2]"]),
        (RACK, {"per": "node"}, ["x[n]"]),
        (RACK, {"per": "chip"}, ["x[n, c]"]),
        (RACK, {"count": 2, "per": "node"}, ["x[n, 0..1]"]),
        # the outermost group is there once
        (RACK, {"per": "rack"}, ["x[0]"]),
        (RACK, {"count": 2, "per": "rack"}, ["x[0..1]"]),
        (POD, {"per": "rack"}, ["x[0..2]"]),
        (POD, {"count": 2, "per": "node"}, ["x[0..2, n, 0..1]"]),
        # only as many as there are chips
        (UNEVEN, {"per": "chip"}, ["x[0, 0..1]", "x[1, 0..2]"]),
    ],
)
def test_the_lines_of_add(on, more, lines):
    assert added(on.add("x", "kind", **more), on) == [f"element {l} kind" for l in lines]


def test_elements_are_known_after_others():
    both = ONE.add("cpu", "device").add("sw", "switch", count=2)
    assert added(both.edges([("cpu", ("sw", 1))], "x"), both) == ["edge cpu[0] — sw[1]  x"]


def test_replace_is_in_every_line():
    lines = added(RACK.edges([((..., 0), (..., 1)), ((0, 0), (1, 0))], "x", replace="node"), RACK)
    assert lines == ["edge chip[n, 0] — chip[n, 1]  x  replace node", "edge chip[0, 0] — chip[1, 0]  x  replace node"]


# The part between > and < is marked, and all of the help is there.
@pytest.mark.parametrize(
    "make, message, shown, help",
    [
        (
            lambda: RACK.edges([(0, (0, 1))], "x"),
            "a device here needs 2 numbers, `(node, chip)`, not 1",
            "[(>0<, (0, 1))]",
            "write `(0, 0)` for chip 0 of node 0",
        ),
        (lambda: ONE.edges([(1, (0, 1))], "x"), "a device here needs 1 number, `chip`, not 2", "[(1, >(0, 1)<)]", "write `0` for chip 0"),
        (lambda: ONE.edges([(0, 4)], "x"), "there is no `4`", "[(0, >4<)]", "the last one is `3`"),
        (lambda: ONE.edges([(0, 1), (-1, 0)], "x"), "there is no `-1`: numbers begin at 0", "[(0, 1), (>-1<, 0)]", "the last one is `3`"),
        (lambda: ONE.edges([(True, 0)], "x"), "`True` is not a number", "[(>True<, 0)]", "a device is `0`"),
        (lambda: ONE.edges([(0.5, 0)], "x"), "`0.5` is not a number", "[(>0.5<, 0)]", "a device is `0`"),
        (lambda: RACK.edges([(("n", 0), (0, 1))], "x"), '`"n"` is not a number', '[(>("n", 0)<, (0, 1))]', "for every group, write `...`"),
        (
            lambda: POD.edges([((0, ..., 0), (0, 0, 1))], "x"),
            "`...` can only be the first",
            "[(>(0, ..., 0)<, (0, 0, 1))]",
            "for n in range(4)",
        ),
        (lambda: ONE.edges([(1, 1)], "x"), "this joins `1` with itself", "[>(1, 1)<]", None),
        (lambda: ONE.edges([((...,), 1)], "x"), "this joins `1` with itself", "[>(..., 1)<]", None),
        (
            lambda: ONE.edges([(0, 1), (1, 0)], "x"),
            "`1` and `0` are joined already, by `(0, 1)`",
            "[(0, 1), >(1, 0)<]",
            "the order in a pair says nothing",
        ),
        (
            lambda: RACK.edges([((..., 0), (..., 1)), ((1, 0), (1, 1))], "x"),
            "`(1, 0)` and `(1, 1)` are joined already, by `((..., 0), (..., 1))`",
            None,
            "leave one out",
        ),
        (
            lambda: ONE.edges([(0, 1)], "pcie", replace="node"),
            "links that replace those of `node` need another name than `pcie`, or they would be read as links that join all of its devices evenly",
            None,
            '`.group("node", 4, "pcie", bw=64, shape="ring")`',
        ),
        (lambda: ONE.edges((0, 1), "x"), "`0` is not a pair of devices", "[>0<, 1]", "`[(0, 1), (2, 3)]`"),
        (lambda: ONE.edges([(0, 1, 2)], "x"), "`(0, 1, 2)` is not a pair", "[>(0, 1, 2)<]", "`[(0, 1), (2, 3)]`"),
        (lambda: UNEVEN.edges([((..., 2), (0, 2))], "x"), "there is no `(0, 2)`", "[((..., 2), >(0, 2)<)]", "the last one is `(1, 2)`"),
        (lambda: ONE.edges([("chip[0]", 1)], "x"), "a device is written with numbers, not as `chip[0]`", '[(>"chip[0]"<, 1)]', "write `0`"),
        (lambda: CARDS.edges([("nic[n, 1]", (0, 0))], "x"), "a device is written with numbers", None, 'write `("nic", ..., 1)`'),
        (
            lambda: RACK.edges([("chip[n, 9]", (0, 0))], "x"),
            "a device is written with numbers",
            None,
            "write `(0, 0)` for chip 0 of node 0",
        ),
        (lambda: ONE.edges([(("chip", 2), 1)], "x"), "a `chip` is written without its name", '[(>("chip", 2)<, 1)]', "write `2`"),
        (lambda: ONE.add("switch", "s").edges([(0, "swich")], "x"), "there is no `swich`", '[(0, >"swich"<)]', "did you mean"),
        (lambda: ONE.edges([(0, "sw")], "x"), "there is no `sw`", '[(0, >"sw"<)]', 'add it first: `.add("sw", …)`'),
        (lambda: CARDS.edges([((0, 0), ("sw", 0))], "x"), "there is no `sw`", '[((0, 0), >("sw", 0)<)]', 'add it first: `.add("sw", …)`'),
        (lambda: SWITCHES.edges([(0, "sw")], "x"), '`sw` needs 1 number, `("sw", number)`, not 0', '[(0, >"sw"<)]', 'write `("sw", 0)`'),
        (
            lambda: SWITCHES.edges([(0, ("sw", ...))], "x"),
            "`...` stands for the numbers of groups",
            None,
            'write every number: `("sw", 0)`',
        ),
        (
            lambda: CARDS.edges([((0, 0), ("nic", ...))], "x"),
            "`...` stands for the numbers of groups",
            None,
            'write `("nic", ..., 0)` for number 0 of every node',
        ),
        (
            lambda: ONE.add("cpu", "device").edges([(0, ("cpu", 0))], "x"),
            "`cpu` has no number",
            '[(0, >("cpu", 0)<)]',
            'there is only one: write `"cpu"`',
        ),
    ],
)
def test_a_wrong_pair(make, message, shown, help):
    text = said(make)
    assert text.startswith(f"<topology>: {message}")
    if shown:
        before, wrong, after = re.split("[<>]", f".edges({shown}, ")
        assert f"\n  | {before}{wrong}{after}" in text and f"\n  | {' ' * len(before)}{'^' * len(wrong)}\n" in text + "\n"
    assert (help in text.partition("\n  help: ")[2]) if help else "help" not in text


def test_a_wrong_pair_of_many():
    text = said(lambda: ONE.edges([(c, c + 1) for c in range(40)], "x", bw=3))
    mark = " " * len(".edges([…, (3, ") + "^"
    assert (
        text
        == f'<topology>: there is no `4`\n  | .edges([…, (3, 4), …], "x", bw=3)\n  | {mark}\n  help: the last one is `3`\n  help: it is pair 4 of 40'
    )
    # nothing is left out before the first, or after the last
    assert ".edges([(9, 0), …], " in said(lambda: ONE.edges([(9, 0)] * 20, "x"))
    assert ".edges([…, (0, 1)], " in said(
        lambda: Topology("chip").group("node", 40, "a").edges([(c, c + 1) for c in range(39)] + [(0, 1)], "x")
    )


@pytest.mark.parametrize(
    "make, message, shown, help",
    [
        (lambda: ONE.add("sw[0..1]", "s"), "`sw[0..1]` is not a name", '.add(">sw[0..1]<", "s")', 'write `.add("sw", "s", count=2)`'),
        (lambda: RACK.add("nic[n, 0..1]", "s"), "`nic[n, 0..1]` is not a name", None, 'write `.add("nic", "s", count=2, per="node")`'),
        (lambda: RACK.add("x[3, 4]", "s"), "`x[3, 4]` is not a name", None, "write how many there are"),
        (lambda: RACK.add("nic", "s", per="nod"), "there is no level `nod`", '.add("nic", "s", per=>"nod"<)', "did you mean"),
        (lambda: RACK.add("nic", "s", per="z"), "there is no level `z`", None, "there is `chip`, `node`, `rack`"),
        (lambda: RACK.add("nic", "s", count=0), "a count must be 1 or more", '>.add("nic", "s", count=0)<', None),
        (lambda: CARDS.add("nic", "s"), "there is a `nic` already", '>.add("nic", "s")<', "write `count=`"),
        (lambda: Topology("chip").add("nic", "s"), "there is no group yet", '>.add("nic", "s")<', "begin with `.group"),
    ],
)
def test_a_wrong_element(make, message, shown, help):
    text = said(make)
    assert text.startswith(f"<topology>: {message}")
    if shown:
        before, wrong, after = re.split("[<>]", shown)
        assert f"\n  | {before}{wrong}{after}\n  | {' ' * len(before)}{'^' * len(wrong)}" in text
    assert (help in text.partition("\n  help: ")[2]) if help else "help" not in text


def test_what_is_no_list_and_no_number():
    with pytest.raises(TypeError, match="a list of pairs"):
        ONE.edges("ab", "x")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="has to be an `int`, not `True`"):
        ONE.add("sw", "s", count=True)


def said(make) -> str:
    with pytest.raises(ModelError) as e:
        make()
    return str(e.value).strip()
