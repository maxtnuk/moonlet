"""Attention looks at an axis twice. What is said if it has one name for both, and that the help repairs it."""

import re

import pytest
from helpers import text_of

from moonlet.errors import ModelError
from moonlet.model import build

HEAD = """\
from moonlet.ops import dot, rename, silu, softmax
from moonlet.weights import Params


class P[hidden, head, hd](Params):
    q: {head, hd, hidden}
    k: {head, hd, hidden}
    v: {head, hd, hidden}
    o: {hidden, head, hd}


"""
GROUP = "def attention[tok, hidden, head, hd, t](x: {tok, hidden}, p: P[hidden, head, hd]) -> {tok, hidden}:"
PLAIN = "def attention[tok, hidden, hd, t](x: {tok, hidden}, wq: {hd, hidden}, wk: {hd, hidden}, wv: {hd, hidden}) -> {tok, hd}:"
BATCH = "def attention[batch, tok, hidden, hd, t](x: {batch, tok, hidden}, w: {hd, hidden}) -> {batch, tok, hd}:"
HEADS = ["q = dot(x, p.q, over=hidden)", "k = dot(x, p.k, over=hidden)", "v = dot(x, p.v, over=hidden)"]
ONE = ["q = dot(x, wq, over=hidden)", "k = dot(x, wk, over=hidden)", "v = dot(x, wv, over=hidden)"]
SEEN = "seen = softmax(dot(q, k, over=hd) * 0.5, over=t)"
OUT = "return dot(dot(seen, v, over=t), p.o, over=(head, hd))"
CASES = {
    "heads": (GROUP, [*HEADS, SEEN, OUT]),
    "no heads": (PLAIN, [*ONE, SEEN, "return dot(seen, v, over=t)"]),
    "the scores have a name": (
        GROUP,
        [*HEADS, "scores = dot(q, k, over=hd)", "scaled = scores * 0.5", "seen = softmax(scaled, over=t)", OUT],
    ),
    "over several lines": (GROUP, [*HEADS, "seen = softmax(\n        dot(q, k, over=hd),\n        over=t,\n    )", OUT]),
    "one formula": (GROUP, [*HEADS, "return dot(dot(softmax(dot(q, k, over=hd), over=t), v, over=t), p.o, over=(head, hd))"]),
}


def source(head: str, lines: list[str]) -> str:
    return HEAD + "\n    ".join([head, *lines]) + "\n"


def problem(model):
    with pytest.raises(ModelError) as e:
        text_of(model, sizes(model))
    (p,) = e.value.problems
    return p


def sizes(model) -> dict[str, int]:
    return {str(a): 4 for a in model.__type_params__ if str(a) != "t"}


def repaired(text: str, help: tuple[str, ...], until: bool = False) -> str:
    """The file with what the help says, and nothing else."""
    lines = text.split("\n")
    said = "\n".join(help)
    for m in re.finditer(r"write `over=(\w+)` for `over=(\w+)` in lines? ([\d, and]+)", said):
        for n in map(int, re.findall(r"\d+", m[3])):
            assert f"over={m[2]}" in lines[n - 1]
            lines[n - 1] = lines[n - 1].replace(f"over={m[2]}", f"over={m[1]}")
        if add := re.search(r"add `(\w+)` to the brackets after `(\w+)`", said):
            lines = [re.sub(rf"(def {add[2]}\[[^\]]*)", rf"\1, {add[1]}", l) for l in lines]
    at, new = re.search(r"write before line (\d+): `(.*)`", said).groups()
    if until:
        new = re.sub(r"(\w+), to=(\w+)\)", r"\1, to=\2, until=\1)", new)
    lines.insert(int(at) - 1, "    " + new)
    return "\n".join(lines)


def right(head: str, lines: list[str], until: str = "") -> str:
    renames = [f"{n} = rename({n}, tok, to=t{until})" for n in "kv"]
    return source(head, [*lines[:3], *renames, *lines[3:]])


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("until", [False, True], ids=["all", "until"])
def test_nothing_has_made_the_axis(written, name, until):
    head, lines = CASES[name]
    text = source(head, lines)
    p = problem(written("forgotten", text)[1].attention)
    assert p.message == "the axis `t` is in no input of `attention`, and nothing has made it yet"
    fixed = written("repaired", repaired(text, p.help, until))[1].attention
    want = written("right", right(head, lines, ", until=tok" if until else ""))[1].attention
    assert text_of(fixed, sizes(fixed)) == text_of(want, sizes(want))


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("declared", [True, False], ids=["with t", "without t"])
def test_the_same_axis_for_both(written, name, declared):
    head, lines = CASES[name]
    text = source(head, lines).replace("over=t)", "over=tok)").replace("over=t,", "over=tok,")
    if not declared:
        text = text.replace(", t](", "](")
    p = problem(written("diagonal", text)[1].attention)
    assert p.message.startswith("the result of `attention` should be `{tok, ")
    fixed = written("repaired", repaired(text, p.help))[1].attention
    want = written("right", right(head, lines))[1].attention
    assert text_of(fixed, sizes(fixed)) == text_of(want, sizes(want))


def test_one_side_is_forgotten(written):
    text = source(GROUP, [*HEADS, "k = rename(k, tok, to=t)", SEEN, OUT])
    p = problem(written("one_side", text)[1].attention)
    assert p.message == "there is no axis `t` in the right side `{tok, head, hd}`"
    (help,) = p.help
    assert help == "if this is to be summed over its `tok`, write `rename(v, tok, to=t)`"
    fixed = written("repaired", text.replace("dot(seen, v,", f"dot(seen, {help.split('write ')[1].strip('`')},"))[1].attention
    assert text_of(fixed, sizes(fixed))


@pytest.mark.parametrize(
    "head, lines",
    [
        # the batch is on both sides too, and nothing says which of them is looked at
        (BATCH, ["q = dot(x, w, over=hidden)", "k = silu(q)", "v = silu(q)", SEEN, "return dot(seen, v, over=t)"]),
        (GROUP, [*HEADS, "k = silu(k)", SEEN, OUT]),
        (GROUP, ["q = dot(x, p.q, over=hidden)", "seen = softmax(dot(q, q, over=hd), over=t)", "return x"]),
        (GROUP, ["seen = softmax(x, over=t)", "return x"]),
    ],
    ids=["a batch", "a name with two values", "one name", "no product"],
)
def test_no_line_is_shown_that_could_be_wrong(written, head, lines):
    p = problem(written("unclear", source(head, lines))[1].attention)
    assert p.help == ("give it to a value first, as in `rename(x, <axis>, to=t)`",)


@pytest.mark.parametrize(
    "lines",
    [
        [*HEADS[:2], "seen = softmax(dot(q, k, over=hd), over=tok)", HEADS[2], OUT.replace("over=t)", "over=tok)")],
        [
            *HEADS[:2],
            "seen = softmax(dot(q, k, over=hd), over=tok)",
            "return dot(dot(seen, dot(x, p.v, over=hidden), over=tok), p.o, over=(head, hd))",
        ],
        ["return dot(x, x, over=tok)"],
    ],
    ids=["a value that comes later", "a value without a name", "no attention"],
)
def test_only_the_shape_is_said(written, lines):
    p = problem(written("unclear", source(GROUP, lines))[1].attention)
    assert p.message.startswith("the result of `attention` should be `{tok, hidden}`")
    assert p.help == ()


def test_a_class_without_its_axes(written):
    text = source(GROUP, [*HEADS, "k = rename(k, tok, to=t); v = rename(v, tok, to=t)", SEEN, OUT])
    text += (
        "\n\ndef model[tok, hidden, head, hd](x: {tok, hidden}, p: P[hidden, head, hd]) -> {tok, hidden}:\n    return x + attention(x, p)\n"
    )
    left_out = text.replace("p: P[hidden, head, hd]) -> {tok, hidden}:", "p: P) -> {tok, hidden}:", 1)
    # that the call gives too many values would be wrong
    p = problem(written("left_out", left_out)[1].model)
    assert (p.message, p.help) == ("`P` has the axes `hidden`, `head`, `hd`, but 0 are given", ("write `P[hidden, head, hd]`",))
    fewer = left_out.replace("attention[tok, hidden, head, hd, t]", "attention[tok, hidden, hd, t]")
    p = problem(written("fewer", fewer)[1].model)
    (help,) = p.help
    assert help == "write `P[hidden, head, hd]`, and add `head` to the brackets after `attention`: `attention[tok, hidden, hd, t, head]`"
    _, whole, brackets = re.fullmatch(r"(write) `(P\[.*?\])`, and .*: `(.*)`", help).groups()
    fixed = written("repaired", fewer.replace("p: P)", f"p: {whole})").replace("attention[tok, hidden, hd, t]", brackets))[1].model
    want = written("right", text)[1].model
    assert text_of(fixed, sizes(fixed)) == text_of(want, sizes(want))


def test_a_loop_says_nothing_else(written):
    text = source("def step[tok, hidden, head, hd](x: {tok, hidden} @ silu, p: P[hidden, head, hd]):", ["return x"]).replace(
        "import Params", "import Params, Stack"
    )
    text += "\n\ndef model[tok, hidden, head, hd, layer](x: {tok, hidden}, p: Stack[layer, P[hidden, head, hd]]):\n    for q in p:\n        x = step(x, q)\n    return x\n"
    assert problem(written("in_a_loop", text)[1].model).message == "after the `@` comes an element type, not `silu`"


def test_a_value_that_comes_later_has_a_help_of_its_own(written):
    text = source(GROUP, [*HEADS[:2], "scores = dot(q, k, over=hd)", HEADS[2], "seen = softmax(scores, over=t)", OUT])
    p = problem(written("later", text)[1].attention)
    assert p.help[0].endswith("before line 15: `k = rename(k, tok, to=t)`")
    p = problem(written("one_left", repaired(text, p.help))[1].attention)
    assert p.help == ("if this is to be summed over its `tok`, write `rename(v, tok, to=t)`",)


def test_where_rename_comes_from(written):
    text = source(*CASES["heads"]).replace("dot, rename, silu", "dot, silu")
    p = problem(written("not_imported", text)[1].attention)
    assert p.help[-1] == "`rename` comes from `moonlet.ops`: `from moonlet.ops import rename`"
    fixed = repaired(text, p.help).replace(
        "from moonlet.ops import dot", p.help[-1].split(": ")[1].strip("`") + "\nfrom moonlet.ops import dot"
    )
    model = written("repaired", fixed)[1].attention
    assert text_of(model, sizes(model))


def test_other_calls_are_still_looked_at(written):
    text = source("def part[tok, hidden](x: {tok, hidden}, p: P):", ["return x"])
    text += "\n\ndef model[tok, hidden, head, hd](x: {tok, hidden}, p: P[hidden, head, hd]):\n    return part(x, p, p)\n"
    with pytest.raises(ModelError, match="`part` gets too many values"):
        build(written("too_many", text)[1].model, {"tok": 4, "hidden": 4, "head": 4, "hd": 4})
