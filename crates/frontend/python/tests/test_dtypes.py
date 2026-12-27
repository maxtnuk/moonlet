"""Element types: how they are written, and what does not fit.

PYTEST_DONT_REWRITE: pytest would load another `assert` than the file has.
"""

import inspect

import pytest
from helpers import SIZES, body, fails, text_of

from moonlet import _native, dtypes
from moonlet._source import how_to_import
from moonlet.dtypes import DType, bf16, f16, f32, i32
from moonlet.errors import ModelError
from moonlet.layers import norm
from moonlet.model import Model
from moonlet.ops import convert, dot, flatten, rename, rmsnorm, silu, take, unflatten
from moonlet.weights import Params, Stack

# fmt: off


class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden} @ f16


class Net[tok, hidden, ffn, layer](Params):
    embed: {tok, hidden}
    one: Mlp[hidden, ffn] @ f32
    some: Mlp[hidden, ffn] @ f32 | None
    layers: Stack[layer, Mlp[hidden, ffn]] @ bf16


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    y = silu(dot(x, p.up, over=hidden))
    return convert(dot(convert(y, to=f16), p.down, over=ffn), to=bf16)


def net[tok, hidden, ffn, layer](x: {tok, hidden} @ bf16, p: Net[tok, hidden, ffn, layer] @ bf16) -> {tok, hidden} @ bf16:
    y: {tok, hidden} @ bf16 = x + p.embed
    for q in p.layers:
        y = mlp(y, q)
    return y


def test_groups():
    t = text_of(net, warnings=["nothing reads"])
    assert "  down : {ffn, hidden} f16\n" in t
    assert "  one    : Mlp f32\n" in t
    assert "  layers : Mlp bf16 over layer\n" in t
    assert "\nnet(x : {tok, hidden} bf16, p : Net bf16) -> {tok, hidden} bf16:\n" in t
    assert "  y : {tok, hidden} bf16 = x + p.embed\n" in t


# ---------------- functions that are called ----------------


def exact[tok, hidden](x: {tok, hidden, ...} @ f32) -> {tok, hidden, ...} @ f32:
    return rmsnorm(x, over=hidden)


def moved[t, hidden](x: {t, hidden} @ f32) -> {t, hidden} @ f32:
    return silu(x)


def in_f32[tok, hidden, ffn, t](x: {tok, hidden} @ bf16, w: {tok, ffn, hidden} @ f32, v: {hidden} @ bf16) -> {t, hidden} @ bf16:
    y = exact(convert(x, to=f32)) * dot(exact(w), w, over=(tok, ffn))
    return norm(convert(moved(rename(y, tok, to=t)), to=bf16), v)


def test_types_of_inputs_stay_where_they_are_written():
    t = text_of(in_f32, {"tok": 8, "hidden": 4, "ffn": 16})
    assert "\nexact(x : {tok, hidden} f32) -> {tok, hidden} f32:\n" in t
    # the shape is open, so another shape is another function
    assert "\nexact_2(x : {tok, ffn, hidden} f32) -> {tok, ffn, hidden} f32:\n" in t
    # an axis that the model made has its size there
    assert "\nmoved(x : {t:8, hidden} f32) -> {t" in t
    # a function that names no types takes those that it is given
    assert "\nnorm(x, w)" in t


def halves[tok, head, hd](x: {tok, head, hd} @ bf16) -> {tok, head, hd} @ bf16:
    return silu(x)


def apart[tok, hidden, head, hd](x: {tok, hidden} @ bf16) -> {tok, hidden} @ bf16:
    return flatten(halves(unflatten(x, hidden, to=(head, hd), sizes=(2, ...))), (head, hd), to=hidden)


def test_axes_that_are_taken_apart():
    t = text_of(apart, {"tok": 8, "hidden": 4})
    assert "\nhalves(x : {tok, head:2, hd:2} bf16) -> {tok, head, hd} bf16:\n" in t


# ---------------- default_dtype ----------------


class Rest[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]
    one: Mlp[hidden, ffn] @ f32
    scale: {hidden}


def rest[tok, hidden, ffn, layer](x: {tok, hidden}, ids: {tok} @ i32, layers: Stack[layer, Mlp[hidden, ffn]], p: Rest[hidden, ffn, layer]) -> {tok, hidden}:
    for q in p.layers:
        x = mlp(x, q)
    for q in layers:
        x = mlp(x, q)
    return x * p.scale * take(convert(p.one.up, to=bf16), ids, over=ffn)


def test_the_default_is_for_those_that_say_none():
    t = text_of(rest, default_dtype=bf16, warnings=["nothing reads"])
    # what is written stays: `@ i32` of an input, `@ f16` of a weight, `@ f32` of a group in the group
    head = t[t.index("\nrest(") :].split("\n  x = ")[0].split()
    assert " ".join(head) == "rest(x : {tok, hidden} bf16, ids : {tok} i32, layers : Mlp bf16 over layer, p : Rest bf16) -> {tok, hidden}:"
    assert "  up   : {hidden, ffn}\n  down : {ffn, hidden} f16\n" in t and "  one    : Mlp f32\n" in t


def test_a_type_of_a_whole_group_stays():
    groups = Model(net, SIZES)
    assert Model(net, SIZES, default_dtype=f16) == groups


def in_bf16[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn] @ bf16):
    return dot(x, p.up, over=hidden)


def gives_weights[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return in_bf16(x, p)


def test_a_function_that_says_the_default_gets_the_weights():
    assert "gives_weights(x : {tok, hidden} bf16, p : Mlp bf16)" in text_of(gives_weights, default_dtype=bf16, warnings=["nothing reads"])
    fails("should be weights of `bf16`, but they are `f32`", f=gives_weights)


def plain[tok, hidden](x: {tok, hidden}, w: {hidden}) -> {tok, hidden}:
    return silu(x) * w


def test_the_usual_default():
    # what `help(Model)` shows is what the text means
    assert inspect.signature(Model.__init__).parameters["default_dtype"].default == DType(_native.dtypes()[2])
    m = Model(plain, {"tok": 8, "hidden": 4})
    assert "\nplain(x : {tok, hidden}, w : {hidden}) -> {tok, hidden}:\n" in m.text
    assert Model(plain, {"tok": 8, "hidden": 4}, default_dtype=f32) == m
    assert repr(Model(plain, {"tok": 8, "hidden": 4}, default_dtype=bf16)) == "Model(plain, {'tok': 8, 'hidden': 4}, default_dtype=bf16)"


def with_dtype[tok](x: {tok}, dtype: DType = f32):
    return convert(x, to=dtype)


def test_a_setting_called_dtype_is_that_of_the_function():
    t = text_of(with_dtype, dtype=f16, default_dtype=bf16)
    assert "\nwith_dtype(x : {tok} bf16):\n  return convert(x, to=f16)\n" in t


def with_default_dtype[tok](x: {tok}, default_dtype: DType = f32):
    return convert(x, to=default_dtype)


@pytest.mark.parametrize("settings", [{}, {"default_dtype": bf16}], ids=["not given", "given"])
def test_a_setting_called_default_dtype(settings):
    says = "the setting `default_dtype` of `with_default_dtype` can get no value, because `Model` has an argument of this name"
    fails(says, "help: give the setting another name, such as `dtype`", f=with_default_dtype, **settings)


@pytest.mark.parametrize(
    ("given", "advice"), [(bf16, "bf16"), (i32, "…"), ("bf16", "…")], ids=["one that it can be", "whole numbers", "a text"]
)
def test_dtype_for_a_function_without_it(given, advice):
    says = f"help: write `default_dtype={advice}` for the inputs and weights that say no element type"
    fails("`plain` has no input `dtype`", says, f=plain, dtype=given)


@pytest.mark.parametrize(
    ("given", "says"),
    [
        ("bf16", "has to be an element type, not `'bf16'`\n  help: write `bf16`: `from moonlet.dtypes import bf16`"),
        (None, "has to be an element type, not `None`\n  help: `from moonlet.dtypes import bf16`"),
        (i32, "cannot be `i32`. It has to be one of `bf16`, `f16`, `f32`, `f64`, because it is also for the weights\n  help: write `i32` at each"),
        (DType("nvfp4"), "cannot be `nvfp4`. It has to be one of"),
    ],
    ids=["a text", "nothing", "whole numbers", "a type of another program"],
)
def test_what_the_default_cannot_be(given, says):
    fails(f"\n`default_dtype` {says}", f=plain, default_dtype=given)


def test_the_help_without_sizes_keeps_the_default():
    with pytest.raises(ModelError) as e:
        Model(plain, default_dtype=bf16)
    assert str(e.value).endswith('help: write `Model(plain, {"tok": …, "hidden": …}, default_dtype=bf16)`')


def test_numbers_of_entries_say_their_own_type():
    fails("have to be whole numbers, but are `bf16`", "as in `ids: {tok} @ i32`", f=not_whole, default_dtype=bf16)


# ---------------- convert ----------------


def by_setting[tok](x: {tok} @ bf16, to: DType):
    return silu(convert(x, to=to))


def one_of_two[tok](x: {tok} @ bf16, wide: bool):
    return convert(x, to=dtypes.f64 if wide else f32)


@pytest.mark.parametrize(
    "model, settings, line",
    [
        (by_setting, {"to": f32}, "return silu(convert(x, to=f32))"),
        (one_of_two, {"wide": True}, "return convert(x, to=f64)"),
        (one_of_two, {"wide": False}, "return convert(x, to=f32)"),
    ],
    ids=["a setting", "the one", "the other"],
)
def test_convert(model, settings, line):
    assert body(text_of(model, **settings), model.__name__) == [line]


nvfp4 = DType("nvfp4")


def outside[tok, hidden](x: {tok, hidden} @ nvfp4(hidden)):
    return convert(x, to=nvfp4(tok))


def test_an_element_type_of_another_program():
    # the checker of this package does not know it, but another program can
    model = Model(outside, {"tok": 8, "hidden": 4})
    assert "outside(x : {tok, hidden} nvfp4(hidden)):\n  return convert(x, to=nvfp4(tok))\n" in model.text
    with pytest.raises(ModelError) as e:
        model.check()
    assert "there is no element type `nvfp4`" in e.value.problems[0].message
    assert "`examples/nvfp4`" in e.value.problems[0].help[0]


def test_the_names():
    names, _, usual = _native.dtypes()
    assert sorted(names) == sorted(v.name for v in vars(dtypes).values() if isinstance(v, DType))
    assert all(getattr(dtypes, n) == DType(n) for n in [*names, usual])


def test_annotations_can_be_evaluated():
    tok, hidden = outside.__type_params__
    assert outside.__annotations__ == {"x": ({tok, hidden}, nvfp4)}


# ---------------- mistakes ----------------


def not_a_type[tok, hidden](x: {tok, hidden} @ silu, y: {tok} @ f32 @ f16, z: {tok} @ nvfp4(ffn)):
#                                              ^^^^ after the `@` comes an element type, not `silu`
#                                              help: `from moonlet.dtypes import bf16`
#                                                                     ^^^ this has two element types
#                                                                     help: write one
#                                                                                           ^^^ `ffn` is not an axis of `not_a_type`
#                                                                                           help: axes stand in brackets after the name: `not_a_type[tok, hidden, ffn]`
    return x


def weights_of_another[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn] @ bf16):
    return in_f16(x, p)
#                    ^ the input `p` of `in_f16` should be weights of `f16`, but they are `bf16`
#                    help: write the element type where the weights come into the model, or leave it out here


def in_f16[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn] @ f16):
    return dot(x, p.up, over=hidden)


def two_types[tok, hidden](x: {tok, hidden} @ bf16, w: {hidden} @ f32):
    return x * w
#          ^^^^^ the left side is `bf16` and the right side is `f32`
#          help: nothing is converted by itself; write `convert(…, to=bf16)` or `convert(…, to=f32)`


def one_is_unsaid[tok, hidden, ffn](x: {tok, hidden} @ bf16, p: Mlp[hidden, ffn]):
    return dot(x, p.up, over=hidden)
#          ^^^^^^^^^^^^^^^^^^^^^^^^^ the left side is `bf16` and the right side is `f32`
#          help: nothing is converted by itself; write `convert(…, to=bf16)` or `convert(…, to=f32)`
#          help: or write an element type for `p.up` of `one_is_unsaid`: it has none, so it is `f32`


def another_result[tok, hidden](x: {tok, hidden} @ bf16) -> {tok, hidden} @ f32:
    return silu(x)
#          ^^^^^^^ the result of `another_result` should be `f32`, but is `bf16`
#          help: nothing is converted by itself; write `convert(…, to=f32)`


def another_input[tok, hidden](x: {tok, hidden} @ bf16):
    return exact(x)
#          ^^^^^^^^ the input `x` of `exact` should be `f32`, but is `bf16`
#          help: nothing is converted by itself; write `convert(…, to=f32)`


def not_whole[tok, hidden](ids: {tok}, w: {hidden, tok}):
    return take(w, ids, over=tok)
#          ^^^^^^^^^^^^^^^^^^^^^^ these are numbers of entries of `tok`, so they have to be whole numbers, but are `f32`
#          help: write the element type where they come in, as in `ids: {tok} @ i32`


def whole[tok, ctx, hidden](ids: {tok} @ i32, w: {ctx, hidden}):
    return take(w, ids, over=ctx)


def unknown[tok](x: {tok}):
    return convert(x, to=silu)
#                        ^^^^ `to` has to be an element type, not `silu`
#                        help: `from moonlet.dtypes import bf16`


# fmt: on


def test_whole_numbers():
    assert "w[ctx=ids]" in text_of(whole, {"tok": 8, "ctx": 9, "hidden": 4})


@pytest.mark.parametrize(
    ("said", "advice"),
    [
        ("i32", "`from moonlet.dtypes import i32`"),
        ("int32", "write `i32`: `from moonlet.dtypes import i32`"),
        ("torch.bfloat16", "write `bf16`: `from moonlet.dtypes import bf16`"),
        ("np.float32", "write `f32`: `from moonlet.dtypes import f32`"),
        ("'i32'", "write `i32`: `from moonlet.dtypes import i32`"),
        ("'torch.int32'", "write `i32`: `from moonlet.dtypes import i32`"),
        ("torch.uint8", "`from moonlet.dtypes import bf16`"),
        ("Any", "`from moonlet.dtypes import bf16`"),
    ],
)
def test_the_import_is_of_the_type_that_was_meant(said, advice):
    assert how_to_import(said) == advice


def test_a_type_that_was_not_imported(written):
    with pytest.raises(ModelError) as e:
        Model(written("no_import", "def f[t](ids: {t} @ i32):\n    return ids\n")[1].f, {"t": 4})
    assert [(p.message, *p.help) for p in e.value.problems] == [
        ("after the `@` comes an element type, not `i32`", "`from moonlet.dtypes import i32`")
    ]


def test_mistakes(mistakes):
    mistakes({f: {} for f in [not_a_type, weights_of_another, two_types, one_is_unsaid, another_result, another_input, not_whole, unknown]})
