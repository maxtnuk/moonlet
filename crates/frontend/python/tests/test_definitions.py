"""Operations that a model defines with `op`."""

import math
import re
from pathlib import Path

import numpy as np
import pytest
from helpers import fails, text_of

from moonlet import _native, ops
from moonlet._eval.builder import Builder
from moonlet._instead import no_operation
from moonlet.dtypes import DType, i32
from moonlet.model import Model
from moonlet.ops import op, silu, sort
from moonlet.placement import Placement
from moonlet.topology import Topology

try:
    import torch
except ModuleNotFoundError:
    torch = None

SIZES = {"tok": 8, "hidden": 4}
nvfp4 = DType("nvfp4")


@op
def gelu[*rest](x: {*rest}) -> {*rest}:
    """A text is no code."""


@op(whole="over", at_most={"k": "over"})
def top_k[*rest, over, k](x: {*rest, over}) -> ({*rest, k}, {*rest, k} @ i32): ...


@op(whole="over")
def pick[*rest, over](x: {*rest, over}, at: {over}, *, n: int, eps: float = 1e-6) -> {*rest}: ...


def best_of[tok, hidden, best](x: {tok, hidden}, k: int):
    v, i = top_k(gelu(x), over=hidden, k=(best, k))
    return sort(v, over=best)


def test_lines_and_calls():
    text = text_of(best_of, SIZES, warnings=["nothing reads `i`"], k=2)
    assert text.startswith("""dim tok:8, hidden:4

op gelu x{*} -> {*}
op sort x{*, over} -> {*, over} whole over
op top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

best_of(""")
    assert "  v, i = top_k(gelu(x), over=hidden, k=best:2)\n" in text


def picked[tok, hidden](x: {tok, hidden}, at: {hidden}):
    return pick(x, at, n=3, over=hidden) + pick(at=at, x=x, over=hidden, n=0, eps=0.5)


def test_values_in_order_and_numbers_by_name():
    """The order is that of the definition, and the usual number of the head is written too."""
    line = "return pick(x, at, over=hidden, n=3, eps=1e-6) + pick(x, at, over=hidden, n=0, eps=0.5)"
    assert line in text_of(picked, SIZES)


def test_for_two_chips():
    """The same line is in the system, and says that `hidden` has to be whole, so it is gathered."""
    m = Model(best_of, SIZES, k=2)
    topology = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n"
    system = Placement(m, topology, "place best_of on G:\n  chip: tok\n").compile().text
    assert "op top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over" in system
    (g,) = Placement(m, topology, "place best_of on G:\n  chip: hidden\n").compile().gathers
    assert g.axes == ("hidden",)


@op(linear=(("a", "c"), ("b", "c")))
def fused[*rest](a: {*rest}, b: {*rest}, c: {*rest}) -> {*rest}: ...


def product_and_sum[tok, hidden](x: {tok, hidden}, y: {tok, hidden}):
    return fused(x, y, x)


def test_operands_that_can_be_partial_sums():
    assert "op fused a{*}, b{*}, c{*} -> {*} linear (a, c), linear (b, c)\n" in text_of(product_and_sum, SIZES)


def used[tok, hidden](x: {tok, hidden}, act):
    return act(x)


def test_as_a_setting():
    assert "return gelu(x)" in text_of(used, SIZES, act=gelu)
    assert "return silu(x)" in text_of(used, SIZES, act=silu)


def test_from_another_file(written):
    written("their_ops", "from moonlet.ops import op\n\n@op\ndef relu[*rest](x: {*rest}) -> {*rest}: ...\n")
    _, m = written(
        "their_model", "from their_ops import relu\nimport their_ops\n\ndef f[a](x: {a}):\n    return relu(x) + their_ops.relu(x)\n"
    )
    assert "op relu x{*} -> {*}" in (text := text_of(m.f, {"a": 2}))
    assert "return relu(x) + relu(x)" in text


def test_nothing_is_run():
    with pytest.raises(TypeError, match="`gelu` is not computed by Python"):
        gelu(None)
    with pytest.raises(TypeError, match="from a function, not from `Operation"):
        op(gelu)
    with pytest.raises(TypeError, match="from a function, not from `'x'`"):
        op(whole="over")("x")
    with pytest.raises(TypeError, match="does not take `wohle`\n  help: it takes `whole`, `sum`"):
        op(wohle="over")


def test_an_older_definition_is_told_what_to_write(written):
    """It was a text, and the axes were arguments of the head."""
    says = []
    with pytest.raises(TypeError) as e:
        op("x{*, over} -> {*, over} whole over")
    says.append(str(e.value))
    for name in ("Axis", "NewAxis"):
        with pytest.raises(ImportError) as e:
            exec(f"from moonlet.ops import {name}")
        says.append(str(e.value))
    for i, text in enumerate(says):
        rules, head = re.search(r"write `(@op.*?)` above `(def .*)`", text).groups()
        _, m = written(
            f"older_{i}", f"from moonlet.ops import op\n{rules}\n{head}\ndef model[tok](x: {{tok}}):\n    return f(x, over=tok)\n"
        )
        assert "op f x{*, over} -> {*, over} whole over" in Model(m.model, {"tok": 8}).text


@pytest.mark.parametrize(
    ("definition", "line"),
    [
        ("@op\ndef f[*rest](x: {*rest}) -> {*rest}: ...", "x{*} -> {*}"),
        ("@op()\ndef f[*rest](x: {*rest}) -> {*rest}: ...", "x{*} -> {*}"),
        ("@ops.op\ndef f[*others](x: {*others}) -> {*others}: ...", "x{*} -> {*}"),
        ("@op\ndef f[a, *rest](x: {a, *rest}) -> {a, *rest}: ...", "x{*, a} -> {*, a}"),
        ("@op\ndef f[b, a](x: {a, b}) -> {b}: ...", "x{a, b} -> {b}"),
        ("@op(whole='a')\ndef f[a](x: {a}) -> {}: ...", "x{a} -> {} whole a"),
        ("@op(whole='a', sum='b')\ndef f[a, b](x: {a, b}) -> {a}: ...", "x{a, b} -> {a} whole a, sum b"),
        ("@op(sum='b', whole='a')\ndef f[a, b](x: {a, b}) -> {a}: ...", "x{a, b} -> {a} sum b, whole a"),
        ("@op(whole=('a', 'b'))\ndef f[a, b](x: {a, b}) -> {a, b}: ...", "x{a, b} -> {a, b} whole a, whole b"),
        (
            "@op(at_most={'k': 'a', 'j': 'b'})\ndef f[*r, a, b, j, k](x: {*r, a, b}) -> {*r, k, j}: ...",
            "x{*, a, b} -> {*, k, j} k <= a, j <= b",
        ),
        ("@op(linear='y')\ndef f[*r](x: {*r}, y: {*r}) -> {*r}: ...", "x{*}, y{*} -> {*} linear y"),
        ("@op(linear=(('x',), ('y',)))\ndef f[*r](x: {*r}, y: {*r}) -> {*r}: ...", "x{*}, y{*} -> {*} linear x, linear y"),
        ("@op(linear=(('x', 'y'),))\ndef f[*r](x: {*r}, y: {*r}) -> {*r}: ...", "x{*}, y{*} -> {*} linear (x, y)"),
        ("@op\ndef f[*r](x: {*r}, *, n: int, by: float = 2) -> {*r} @ i32: ...", "x{*} n=number by=decimal -> {*} i32"),
        ("A = 'a'\n@op(whole=A)\ndef f[a](x: {a}) -> {a}: ...", "x{a} -> {a} whole a"),
    ],
)
def test_each_form_is_a_line(written, definition, line):
    _, m = written("form", f"from moonlet import ops\nfrom moonlet.dtypes import i32\nfrom moonlet.ops import op\n\n{definition}\n")
    b = Builder()
    found = b.heads.read(m.f)
    assert not b.problems and found[0].line == f"op f {line}"


def test_the_file_has_changed(written):
    head = "from moonlet.ops import op\n\ndef f[a](x: {a}):\n    return g(x)\n\n"
    before = '@op(whole="b")\ndef g[b](x: {b}) -> {b}: ...\n'
    path, m = written("changing", head + before)
    for old, new in (("whole", "sum"), ('"b"', '"c"'), ("-> {b}", "-> {c}"), ('(whole="b")', "")):
        path.write_text(head + before.replace(old, new), encoding="utf-8")
        fails(
            "g",
            *(["the rules of `g`"] if old in ("whole", '(whole="b")') else ["is not what", "Start Python again"]),
            f=m.f,
            sizes={"a": 2},
        )


# ---------------- mistakes ----------------
# fmt: off


def unchanged(f):
    return f


@op(whole="ovre")
#         ^^^^^^ `typo` has no axis `ovre`
#         help: did you mean `over`?
def typo[*rest, over](x: {*rest, over}) -> {*rest, over}: ...


@op
def no_limit[*rest, over, k](x: {*rest, over}) -> {*rest, k}: ...
#                         ^ nothing says how long the new axis `k` can be
#                         help: add `at_most={"k": "over"}` to `@op`, if it takes the place of `over`


@op
def no_old[*rest, k](x: {*rest}) -> {*rest, k}: ...
#                 ^ nothing says how long the new axis `k` can be
#                 help: add `at_most={"k": "over"}` to `@op`, where `over` is the axis of an input whose place it takes


@op(sum="a")
def no_limit_and_a_sum[a, b, k](x: {a, b}) -> {k}: ...
#                            ^ nothing says how long the new axis `k` can be
#                            help: add `at_most={"k": "b"}` to `@op`, if it takes the place of `b`


@op
def twice[*rest](x: {*rest, *rest}) -> {*rest}: ...
#                           ^^^^^ `*rest` cannot be used here: this shape has `*rest` already


@op(whole="over", sum="over")
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `over` has two rules
def two_rules[*rest, over](x: {*rest, over}) -> {*rest}: ...


@op(sum="over")
#^^^^^^^^^^^^^^ `over` is summed away, so no result can have it
def summed[*rest, over](x: {*rest, over}) -> {*rest, over}: ...


@op(whole=3)
#         ^ `whole` takes axes by name
#         help: write `whole="a"` for one, or `whole=("a", "b")` for several
def number_rule[a](x: {a}) -> {a}: ...


@op(at_most="k")
#           ^^^ `at_most` takes axes by name
#           help: write `at_most={"k": "over"}` if `k` takes the place of `over`
def text_limit[a, k](x: {a}) -> {k}: ...


@op(whole="*rest")
#         ^^^^^^^ `*rest` can have no rule: each device computes its piece of these axes alone
#         help: an axis with a rule needs a name
def rule_of_rest[*rest](x: {*rest}) -> {*rest}: ...


@op(linear=("x", "y"))
#          ^^^^^^^^^^ `linear` does not say which values can be parts of a sum together
#          help: write `linear=(("x", "y"),)` if both have to be, as in `x + y`
#          help: write `linear=(("x",), ("y",))` if only one of them can be, as in `x * y`
def both_or_one[*rest](x: {*rest}, y: {*rest}) -> {*rest}: ...


@op(linear="z")
#          ^^^ `linear_typo` has no input `z`
def linear_typo[*rest](x: {*rest}) -> {*rest}: ...


@op
def two_rests[*rest, *more](x: {*rest}, y: {*more}) -> {*rest}: ...
#                    ^^^^^ `two_rests` has `*rest` already, so it cannot have `*more`
#                    help: `*rest` stands for all axes without a name


@op
def rest_typo[*rest](x: {*rset}) -> {rest}: ...
#                        ^^^^^ `rest_typo` has no `*rset`
#                        help: did you mean `*rest`?
#                                    ^^^^ `rest` is not an axis of `rest_typo`
#                                    help: did you mean `*rest`?


@op
def dots[over](x: {over, ...}) -> {over, ...}: ...
#                        ^^^ the other axes of an operation need a name
#                        help: write `*rest`, here and in the brackets after `dots`
#                                        ^^^ the other axes of an operation need a name
#                                        help: write `*rest`, here and in the brackets after `dots`


@op
def unused[*rest, over](x: {*rest}) -> {*rest}: ...
#                 ^^^^ `over` is in no shape of `unused`
#                 help: leave it out


@op
def lost[*rest](x: {*rest}) -> {}: ...
#                              ^^ `*rest` is missing in this result: every result has the axes without a name
#                              help: write `{*rest}`


@op
def no_rest[*rest, a](x: {a}) -> {*rest, a}: ...
#                                ^^^^^^^^^^ no input of `no_rest` has `*rest`, so no result can have it


@op
def same_name[*rest, x](x: {*rest, x}) -> {*rest}: ...
#                       ^^^^^^^^^^^^^ `x` is an axis and an input of `same_name`
#                       help: give one of them another name


@op
def older[*rest, over](x: {*rest, over}, *, over: object) -> {*rest}: ...
#                                           ^^^^^^^^^^^^ `over` is an axis and an input of `older`
#                                           help: leave it out here: a call gives the axis by its name, `over=…`


@op
def no_shape(x): ...
#            ^ `x` needs a shape
#            help: write `x: {*rest}`, with `*rest` in the brackets after `no_shape`


@op
def no_result[*rest, over](x: {*rest, over}): ...
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `no_result` does not say what it gives
#help: write its shape before the `:`, such as `-> {*rest, over}`


@op
def nothing[*rest]() -> {*rest}: ...
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `nothing` gets no value
#help: write its shape: `nothing[*rest](x: {*rest})`


@op
def number_first[*rest](x: {*rest}, n: int) -> {*rest}: ...
#                                   ^^^^^^ `n` is a number, so it has to stand after a `*`
#                                   help: write `*, n: int` behind the values


@op
def value_last[*rest](x: {*rest}, *, y: {*rest}) -> {*rest}: ...
#                                    ^^^^^^^^^^ after the `*` there are only numbers, `n: int` or `eps: float`, and not `y: {*rest}`
#                                    help: a value stands before the `*`, and an axis only in the brackets


@op
def typed_input[*rest](x: {*rest} @ i32) -> {*rest}: ...
#                                   ^^^ `typed_input` takes values of any type, so its inputs cannot say one
#                                   help: only a result can


@op
def scaled[*rest, a](x: {*rest, a}) -> {*rest, a} @ nvfp4(a): ...
#                                                   ^^^^^^^^ what an operation computes cannot have a scale along an axis
#                                                   help: write another type, and convert the result


@op
def usual[*rest](x: {*rest} = 1) -> {*rest}: ...
#                ^^^^^^^^^^ `x` is no number, so it can have no default


@op
def starred[*rest](*x: {*rest}) -> {*rest}: ...
#                   ^^^^^^^^^^ `starred` needs a name for each of its values, so `*` and `**` cannot be used here


@op
def softmax[*rest](x: {*rest}) -> {*rest}: ...
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `softmax` is always there, so no `op` line can define it
#help: choose another name


@op
def body[*rest](x: {*rest}) -> {*rest}:
    return x
#   ^^^^^^^^ nothing would run this: what `body` computes is up to the device program
#   help: for a formula, remove `@op` and write def body(x: {...}) -> {...}:
#   help: only if a device program of yours computes it, write `...` here


@op(whole="over")
def along[*rest, over](x: {*rest, over}, at: {over}, *, eps: float) -> {*rest, over}:
    return x * at + eps
#   ^^^^^^^^^^^^^^^^^^^ nothing would run this: what `along` computes is up to the device program
#   help: for a formula, remove `@op`, leave `over=` out of the calls, and write def along[rest, over_](x: {rest, over_}, at: {over_}, *, eps: float) -> {rest, over_}:
#   help: only if a device program of yours computes it, write `...` here


@op
#^^ `op` has to be the only decorator of `wrapped`
@unchanged
def wrapped[*rest](x: {*rest}) -> {*rest}: ...


RULE = {"whole": "a"}


@op(**RULE)
#^^^^^^^^^^ the rules of `rules_elsewhere` have to be written here: `@op(whole=…)`
def rules_elsewhere[a](x: {a}) -> {a}: ...


def in_a_model[tok, *rest](x: {tok, *rest}) -> {tok, *rest}:
#                   ^^^^^ `*rest` is only for the head of an operation, below `@op`
#                   help: a shape `{hidden, ...}` takes any other axes
    return x


def star_in_a_shape[tok](x: {*tok}, y: {*rest}) -> {tok}:
#                            ^^^^ `star_in_a_shape` has no `*tok`
#                            help: did you mean `tok`?
#                                       ^^^^^ `star_in_a_shape` has no `*rest`
#                                       help: it stands in brackets after the name of an operation: `star_in_a_shape[*rest, tok]`, below `@op`
    return x


def calls[tok, hidden, best](x: {tok, hidden}, w: {hidden}):
    a, _ = top_k(x, over=hidden, k=2)
#                                  ^ `k` has to be a new axis and its size, not `2`
#                                  help: write `k=(best, 2)`
    b, _ = top_k(x, over=hidden, k=(best, 0))
#                                         ^ a size has to be a number from 1, not `0`
    c, _ = top_k(x, over=hidden, k=(best, 9))
#          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ top_k: the new axis `best:9` must not be longer than `hidden:4`
#          | x   {tok, hidden}
    d, _ = top_k(x, over=hidden, k=(tok, 8))
#                                   ^^^ the value has an axis `tok` already
#                                   | value   {tok, hidden}
#                                   |          ^^^
    e, _ = top_k(w, over=tok, k=(best, 2))
#                        ^^^ there is no axis `tok` in the value `{hidden}`
    g = gelu(x, over=hidden)
#               ^^^^^^^^^^^ `gelu` does not take `over`
#               help: it is called as `gelu(x)`
    h = pick(x, w, over=hidden, n=1.5)
#                                 ^^^ `n` has to be a whole number that is at least 0, not `1.5`
    i = pick(x, x, over=hidden, n=1)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ pick: the definition of `pick` allows no axis `tok` in `at`: `{tok:8, hidden:4} f32`
#       | x    {tok, hidden}
#       | at   {tok, hidden}
    j = pick(x, w, over=tok, n=1)
#                       ^^^ there is no axis `tok` in at `{hidden}`
    k, _ = ops.topk(x, over=hidden, k=2, to=best)
    return x


# fmt: on


def definitions[tok](x: {tok}):
    a = typo(x)
    a = no_limit(x)
    a = no_old(x)
    a = no_limit_and_a_sum(x)
    a = twice(x)
    a = two_rules(x)
    a = summed(x)
    a = number_rule(x)
    a = text_limit(x)
    a = rule_of_rest(x)
    a = both_or_one(x)
    a = linear_typo(x)
    a = two_rests(x)
    a = rest_typo(x)
    a = dots(x)
    a = unused(x)
    a = lost(x)
    a = no_rest(x)
    a = same_name(x)
    a = older(x)
    a = no_shape(x)
    a = no_result(x)
    a = nothing(x)
    a = number_first(x)
    a = value_last(x)
    a = typed_input(x)
    a = scaled(x)
    a = usual(x)
    a = starred(x)
    a = softmax(x)
    a = body(x)
    a = along(x)
    a = wrapped(x)
    a = rules_elsewhere(x)
    return x


def test_mistakes(mistakes):
    models = {
        definitions: {"sizes": {"tok": 8}},
        calls: {"sizes": SIZES},
        in_a_model: {"sizes": {"tok": 8}},
        star_in_a_shape: {"sizes": {"tok": 8}},
    }
    mistakes(models)


def test_two_with_one_name():
    @op(whole="over")
    def gelu[*rest, over](x: {*rest, over}) -> {*rest}: ...

    def both[tok, hidden](x: {tok, hidden}, other):
        return other(x, over=hidden) + mine(x)

    mine = globals()["gelu"]
    fails(
        "the model has two operations `gelu`: `op gelu x{*, over} -> {*} whole over` and `op gelu x{*} -> {*}`",
        f=both,
        sizes=SIZES,
        other=gelu,
    )


def test_one_name_with_a_function():
    @op
    def model[*rest](x: {*rest}) -> {*rest}: ...

    mine = model

    def model[tok](x: {tok}):
        return mine(x)

    fails("`model` is also a function or a class of the model", f=model, sizes={"tok": 8})


# ---------------- operations that are not there ----------------


def no_body(x, y): ...


def no_body_with_keys(x, *, over, n: int, eps: float = 1e-6):
    """A text is no body."""


def no_body_with_two(x, *, a, b): ...


def two_of[tok, hidden](x: {tok, hidden}):
    return no_body_with_two(x, a=tok, b=hidden)


def added[tok, hidden](x: {tok, hidden}):
    return no_body(x, x) + no_body(x, x)


def picked_of[tok, hidden](x: {tok, hidden}):
    return no_body_with_keys(x, over=tok, n=2)


@pytest.mark.parametrize(
    ("model", "head", "definition"),
    [
        (added, no_body, "x{*}, y{*} -> {*}"),
        (two_of, no_body_with_two, "x{*, a, b} -> {*, a, b} whole a, whole b"),
        (picked_of, no_body_with_keys, "x{*, over} n=number eps=decimal -> {*, over} whole over"),
    ],
)
def test_the_definition_for_a_head_without_a_body(model, head, definition, written):
    name = head.__name__
    e = fails(f"`{name}` has no body, so it computes nothing", f=model, sizes=SIZES)
    assert len(e.problems) == 1, "said once, also if it is called twice"
    rules, new = re.search(r"write `(@op.*?)` above `(def .*?)`, with `op` from `moonlet.ops`", str(e)).groups()
    _, m = written(f"pasted_{name}", f"from moonlet.ops import op\n\n{rules}\n{new}\n")
    b = Builder()
    assert b.heads.read(getattr(m, name))[0].line == f"op {name} {definition}"


def no_op[*rest](x: {*rest}) -> {*rest}: ...


def forgotten[tok](x: {tok}):
    return no_op(x)


def test_an_operation_without_op_above_it():
    fails(
        "`*rest` is only for the head of an operation, below `@op`", "write `@op` above it, with `op` from", f=forgotten, sizes={"tok": 8}
    )


OWN = "`@op` above `def foo[*rest](x: {*rest}) -> {*rest}: ...`"
AS_FUNCTION = "with a formula of the operations that there are: `def foo(x: {...}) -> {...}: return …`"


def nowhere[tok](x: {tok}):
    return gelu_of_nowhere(x)  # ty: ignore[unresolved-reference]


def from_ops[tok](x: {tok}):
    return ops.erfc(x)  # ty: ignore[unresolved-attribute]


def from_ops_misspelled[tok](x: {tok}):
    return ops.softmx(x, over=tok)  # ty: ignore[unresolved-attribute]


def of_python[tok](x: {tok}):
    return math.sqrt(x)  # ty: ignore[invalid-argument-type]


def root_of_a_number[tok](x: {tok}, n: int = 3):
    return x * math.sqrt(4) + x / math.sqrt(n * 2)


def other_of_a_number[tok](x: {tok}):
    return x * math.exp(2)


def two_axes[tok, hidden](x: {tok, hidden}):
    return ops.sum(x, over=(tok, hidden))


@pytest.mark.parametrize(
    ("model", "says"),
    [
        (nowhere, ["there is no `gelu_of_nowhere`\n", *(s.replace("foo", "gelu_of_nowhere") for s in (AS_FUNCTION, OWN))]),
        (from_ops, ["`moonlet.ops` has no `erfc`\n", *(s.replace("foo", "erfc") for s in (AS_FUNCTION, OWN))]),
        (from_ops_misspelled, ["did you mean `softmax`?", OWN.replace("foo", "softmx")]),
        (of_python, ["`math.sqrt` cannot be called", "write `sqrt(…)`, with `sqrt` from `moonlet.ops`"]),
        (root_of_a_number, ["`math.sqrt` cannot be called", "help: write `4 ** 0.5`\n", "help: write `(n * 2) ** 0.5`"]),
        (
            other_of_a_number,
            ["`math.exp` cannot be called", "help: compute this number before `Model`, and give it to the model as a setting"],
        ),
        (two_axes, ["one axis is needed here, not 2", "is `sum(sum(x, over=tok), over=hidden)`"]),
    ],
)
def test_an_operation_that_is_not_there(model, says):
    fails(*says, f=model, sizes={k: v for k, v in SIZES.items() if k in {p.__name__ for p in model.__type_params__}})


def test_a_function_of_another_library_is_no_misspelling():
    """`silu` for `selu` would pass every check."""

    @op
    def selw[*rest](x: {*rest}) -> {*rest}: ...

    def model[tok](x: {tok}):
        return selw(selu(x)) + selx(x)  # ty: ignore[unresolved-reference]

    e = fails("there is no `selu`", "there is no `selx`", f=model, sizes={"tok": 8})
    assert [["did you mean `selw`?" in h for h in p.help] for p in e.problems] == [[False, False], [True, False, False]]


def test_no_function_is_recommended_in_itself():
    def bmn[tok](x: {tok}):
        return bnm(x)  # ty: ignore[unresolved-reference]

    (problem,) = fails("there is no `bnm`", f=bmn, sizes={"tok": 8}).problems
    assert not any("did you mean" in h for h in problem.help)


@pytest.mark.parametrize("name", ["erfc", "erfc_", "bmm", "lerp", "expit", "positive", "long", "short", "isin", "cosh_", "partition"])
def test_nothing_like_a_function_of_pytorch_is_recommended(name):
    assert not any("did you mean" in h for h in no_operation(name, ops.__all__))


@pytest.mark.parametrize(
    ("name", "changes", "result"),
    [
        ("matmul", {"over=…": "over=b"}, "{a}"),
        ("mean", {"over=…": "over=b"}, "{a}"),
        ("cat", {"(x, y), (a, b), to=c": "(x, y), (a, tok), to=c"}, "{c, b}"),
        ("view", {}, "{c}"),
    ],
)
def test_what_is_said_for_a_function_of_pytorch_can_be_written(name, changes, result, written):
    (help,) = no_operation(name, ops.__all__)
    formula = re.match(r"write `(.*?)`", help)[1]
    for old, new in changes.items():
        assert old in formula
        formula = formula.replace(old, new)
    imports = re.findall(r"\b(sum|dot|join|flatten)(?=\()", formula)
    text = f"""
from moonlet.ops import {imports[0]}
def model[a, b, c, tok](x: {{a, b}}, y: {{tok, b}}, w: {{b}}, n: int) -> {result}:
    return {formula}
"""
    _, module = written(f"elsewhere_{name}", text)
    assert Model(module.model, {"a": 2, "b": 3, "tok": 5}, n=3).check() is not None


def test_a_method_of_a_tensor_is_a_function_here():
    def model[tok, hidden](x: {tok, hidden}):
        return x.softmax(-1) + x.amax(-1) + x.silu() + x.T

    fails(
        "write `softmax(x, over=…)`, with `softmax` from `moonlet.ops`",
        "write `amax(x, over=…)`, with `amax` from `moonlet.ops`",
        "write `silu(x)`, with `silu` from `moonlet.ops`",
        "leave it out: axes have names here",
        f=model,
        sizes={"tok": 8, "hidden": 4},
    )


def test_an_own_operation_with_an_axis(written):
    help = no_operation("mish", ops.__all__, over=True)[-1]
    definition, head = re.search(r"and `(@op\(.*\))` above `(def .*)`", help).groups()
    text = f"""
from moonlet.ops import op
{definition}
{head}
def model[tok](x: {{tok}}):
    return mish(x, over=tok)
"""
    _, module = written("own_with_axis", text)
    assert "op mish x{*, over} -> {*, over} whole over" in Model(module.model, {"tok": 8}).text


def test_a_call_with_an_axis_gets_an_operation_with_one():
    def model[tok](x: {tok}):
        return mish(x, over=tok)  # ty: ignore[unresolved-reference]

    fails(
        "there is no `mish`",
        '`@op(whole="over")` above `def mish[*rest, over](x: {*rest, over}) -> {*rest, over}: ...`',
        f=model,
        sizes={"tok": 8},
    )


def test_importing_an_operation_that_is_not_there():
    with pytest.raises(ImportError) as e:
        exec("from moonlet.ops import softmx")
    assert str(e.value).startswith("`moonlet.ops` has no `softmx`\n  help: did you mean `softmax`?\n") and "`@op`" in str(e.value)
    # whoever only asks gets the usual answer
    assert not hasattr(ops, "gelu") and getattr(ops, "gelu", None) is None


CELLS = [0.0, 1e-3, -1e-3, 0.3, -0.3, 1.0, -1.0, 2.5, -2.5, 9.0, -9.0, 30.0, -30.0, 100.0, -100.0, 1e4, -1e4, 1e15, -1e15]


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
@pytest.mark.parametrize("name", [n for n, *_ in _native.formulas()])
def test_the_formulas_are_the_functions_of_pytorch(written, name):
    """What the help says to write, pasted into a file as it is. A cell that is infinite divided by infinite would not be equal."""
    with pytest.raises(ImportError) as e:
        exec(f"from moonlet.ops import {name}")
    imports, head = re.search(r"write it as a function: (?:`(.*?)`, and )?`(def .*)`", str(e.value)).groups()
    call = f"def f[n](x: {{n}}) -> {{n}}:\n    return {name}(x)\n"
    _, m = written(f"formula_{name}", "\n\n\n".join(filter(None, (imports, head, call))))
    x = np.concatenate([np.array(CELLS), np.random.default_rng(0).normal(size=200) * 4]).astype("float32")
    if name == "rsqrt":
        x = abs(x[1:]) + 1e-6
    plan = Placement(Model(m.f, {"n": len(x)}), Topology("chip").group("node", 1, "nvswitch"), {}).compile()
    with plan.start() as devices:
        y = np.asarray(devices.run(x=x))
    theirs = getattr(torch, name, None) or getattr(torch.nn.functional, name)
    np.testing.assert_allclose(y, theirs(torch.tensor(x)).numpy(), rtol=1e-5, atol=1e-6)


def test_the_page_has_the_formulas():
    page = (Path(__file__).parents[4] / "docs/models/operations.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| `(\w+)\(x\)`.*? \| `(.*?)` \|$", page, re.MULTILINE) == [(n, formula) for n, formula, _ in _native.formulas()]


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
def test_gelu_says_which_one_it_is():
    """The two differ by up to 5e-4, which no check would notice."""

    def model[tok](x: {tok}):
        return ops.gelu(x)  # ty: ignore[unresolved-attribute]

    fails("this is the exact one, ", 'with `approximate="tanh"` has other values', f=model, sizes={"tok": 8})
    (only,) = (only for name, _, only in _native.formulas() if name == "gelu")
    x = torch.linspace(-6, 6, 1000)
    y = eval(only.split("other values: ")[1].strip("`"), {"exp": torch.exp, "x": x})
    assert abs(y - torch.nn.functional.gelu(x, approximate="tanh")).max() < 1e-6
    assert abs(y - torch.nn.functional.gelu(x)).max() > 1e-4


def of_torch[tok](x: {tok}):
    return torch.nn.functional.softmax(x, dim=0)


def own_of_torch[tok](x: {tok}):
    return torch.nn.functional.gelu(x)


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
@pytest.mark.parametrize(
    ("model", "help"),
    [
        (of_torch, "write `softmax(…)`, with `softmax` from `moonlet.ops`"),
        (own_of_torch, "import erf`, and `def gelu(x: {...}) -> {...}: return x * "),
    ],
)
def test_functions_of_pytorch_are_no_model_functions(model, help):
    """The place is in the model, and not in a file of PyTorch."""
    e = fails("cannot be called in a model function", help, f=model, sizes={"tok": 4})
    assert [p.place.file for p in e.problems] == [__file__]


def test_a_size_of_an_axis_that_is_made():
    def model[tok, hidden, head, hd](x: {tok, hidden}):
        return ops.unflatten(x, hidden, to=(head, hd), sizes=(2, ...))

    fails("`hd` is in no input of `model`", "help: leave `hd` out of the sizes in `Model`", f=model, sizes={"tok": 4, "hidden": 8, "hd": 4})
