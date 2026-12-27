"""The operations: which there are, how they are written, and what they need."""

import inspect
import math
import types

import parts
import pytest
from helpers import fails, text_of
from models import Mlp, mlp

from moonlet import _native, ops
from moonlet._eval.settings import OPS
from moonlet.dtypes import f32, i32
from moonlet.model import build
from moonlet.ops import (
    amax,
    convert,
    cos,
    cut,
    dot,
    erf,
    exp,
    flatten,
    join,
    log,
    maximum,
    minimum,
    outer,
    position,
    put,
    rename,
    rmsnorm,
    rotate_half,
    silu,
    sin,
    softmax,
    sort,
    sqrt,
    take,
    topk,
    unflatten,
    window,
)
from moonlet.placement import Placement
from moonlet.weights import Stack

# ---------------- which there are ----------------

# The functions in `ops` are for editors. The list that counts is the one in Rust.
GRAMMAR = {"convert", "cut", "join", "dot", "outer", "position", "flatten", "unflatten", "rename", "take", "put", "window"}


def test_same_names():
    assert {*OPS} - GRAMMAR == {name for name, *_ in _native.operations()}
    assert {n: f.__name__ for n, f in OPS.items()} == {
        n: n
        for n, f in vars(ops).items()
        if n[0] != "_" and n != "op" and isinstance(f, types.FunctionType) and f.__module__ == ops.__name__
    }


@pytest.mark.parametrize("name, axis, new_axis, results, decimal", _native.operations(), ids=lambda v: v if isinstance(v, str) else "")
def test_same_arguments_and_results(name, axis, new_axis, results, decimal):
    s = inspect.signature(getattr(ops, name))
    # Python has the size of a new axis and its name in two arguments
    values = ["a", "b"] if name in ("maximum", "minimum") else ["x"]
    want = [*values, *([axis] if axis else []), *([new_axis, "to"] if new_axis else []), *([decimal] if decimal else [])]
    assert list(s.parameters) == want
    out = s.return_annotation
    assert (1 if out is ops.Tensor else len(out.__args__)) == results


def test_they_cannot_be_run():
    with pytest.raises(TypeError, match="`dot` is not computed by Python"):
        dot(1, 2, over=3)


# ---------------- how they are written ----------------


def cache[tok, ctx, h, t](q: {tok, h}, k: {tok, h}, kc: {ctx, h}, slot: {tok} @ i32):
    kc = put(kc, slot, k, over=ctx)
    s = dot(q, rename(kc, ctx, to=t, until=slot[tok]), over=h)
    return softmax(s, over=t), kc


def test_put_and_rename():
    t = text_of(cache, {"tok": 4, "ctx": 9, "h": 3})
    assert "kc = kc[ctx=slot <- k]" in t
    assert "rename(kc, ctx -> t where t <= slot[tok])" in t


def heads[tok, hidden, head, hd, wide](x: {tok, hidden}, n: int):
    return flatten(silu(unflatten(x, hidden, to=(head, hd), sizes=(n, ...))), (head, hd), to=wide)


def test_unflatten_and_flatten():
    t = text_of(heads, {"tok": 4, "hidden": 8}, n=4)
    assert "unflatten(x, hidden -> head:4, hd)" in t
    assert "head, hd -> wide)" in t


def entry[tok, hidden](x: {tok, hidden}, n: int):
    return take(x, n, over=tok)


@pytest.mark.parametrize("n, written", [(-1, 4), (-5, 0), (3, 3)])
def test_an_entry_as_it_is_written(n, written):
    t = text_of(entry, {"tok": 5, "hidden": 8}, n=n)
    assert f"x[tok={n}]" in t
    assert f"x[tok={written}]" in _native.flatten(t)[0]


def test_an_entry_before_the_first_one():
    fails("`tok` has the entries 0 to 4, so there is no `-6`", f=entry, sizes={"tok": 5, "hidden": 8}, n=-6)


def last_layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Stack[layer, Mlp[hidden, ffn]]):
    return mlp(mlp(x, p[-1]), take(p, -2, over=layer))


def test_layers_from_the_end():
    assert "mlp(mlp(x, p[layer=-1]), p[layer=-2])" in text_of(last_layers)


def cut_apart[tok, mix, pre, post, rest, at](x: {tok, mix}, there: tuple) -> {tok, at}:
    a, b, c = cut(x, mix, to=(pre, post, rest), sizes=there)
    return join((silu(b), c), (post, rest), to=at)


@pytest.mark.parametrize(
    "sizes, written", [((2, 3, 4), "pre:2, post:3, rest:4"), ((2, 3, ...), "pre:2, post:3, rest"), ((..., 3, 4), "pre, post:3, rest:4")]
)
def test_cut_and_join(sizes, written):
    t = text_of(cut_apart, {"tok": 4, "mix": 9}, there=sizes)
    assert f"a, b, c = cut(x, mix -> {written})" in t
    assert "join(silu(b), c, post, rest -> at)" in t
    assert "{post, rest → at}" in _native.flatten(t)[0]


def causal[tok, hidden, k](x: {tok, hidden}, w: {hidden, k}, *, dilation: int = 1) -> {tok, hidden}:
    return ops.sum(window(x, tok, to=(tok, k), dilation=dilation, before=dilation * 3) * w, over=k)


@pytest.mark.parametrize("dilation, written", [(1, "before=3"), (2, "dilation=2, before=6")])
def test_a_causal_convolution(dilation, written):
    t = text_of(causal, {"tok": 9, "hidden": 4, "k": 4}, dilation=dilation)
    assert f"return sum(window(x, tok -> tok, k, {written}) * w, over=k)" in t
    assert f"window x {{tok → tok, k:4, {written}}}" in _native.flatten(t)[0]


def in_channels[batch, hidden, tok, k](x: {batch, hidden, tok}, w: {hidden, k}):
    return ops.sum(window(x, tok, to=(tok, k), before=3) * w, over=k)


def test_the_new_axes_stand_where_the_old_one_was():
    m = build(in_channels, {"batch": 2, "hidden": 4, "tok": 9, "k": 4})
    assert "in_channels : {batch:2, hidden:4, tok:9} f32" in Placement(m, ONE).compile().text


ONE = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n"


def pooled[row, col, ch, down, right, a, b](x: {row, col, ch}, size: int, stride: int) -> {down, right, ch}:
    y = window(x, row, to=(down, a), size=size, stride=stride, before=1, after=1)
    return amax(amax(window(y, col, to=(right, b), size=size, stride=stride, before=1, after=1), over=a), over=b)


@pytest.mark.parametrize("stride, down, right", [(1, 8, 9), (2, 4, 5), (3, 3, 3)])
def test_pooling(stride, down, right):
    m = build(pooled, {"row": 8, "col": 9, "ch": 2}, size=3, stride=stride)
    more = "" if stride == 1 else f"stride={stride}, "
    assert f"y = window(x, row -> down, a:3, {more}before=1, after=1)" in m.text
    last = Placement(m, ONE).compile().text.split(" → ")[-1]
    assert f"{{down:{down}, right:{right}, ch:2}}" in last


def one_value[tok, mix, at](x: {tok, mix}):
    return join((x,), (mix,), to=at)


def one_axis[tok, mix, at](x: {tok, mix}):
    return join((x, x), (mix,), to=at)


def other_axes[tok, mix, far, at](x: {tok, mix}, y: {far, mix}):
    return join((x, y), (mix, mix), to=at)


@pytest.mark.parametrize(
    "f, settings, message",
    [
        (cut_apart, {"there": (2, 3, 5)}, "`mix` has the size 9, which is not the sum of these sizes"),
        (cut_apart, {"there": (2, 7, ...)}, "`mix` has the size 9, which is not the sum of these sizes"),
        (cut_apart, {"there": (2, 3)}, "`sizes` has to have one entry for each of the 3 new axes"),
        (one_value, {}, "`join` needs at least two values"),
        (one_axis, {}, "`join` needs the axis of each of the 2 values"),
        (other_axes, {}, "this value in `join` has `far` instead of `tok`"),
    ],
)
def test_wrong_cut_and_join(f, settings, message):
    sizes = {"tok": 4, "mix": 9} | ({"far": 3} if f is other_axes else {})
    fails(message, f=f, sizes=sizes, **settings)


def there_and_back[tok, hidden, head, hd](x: {tok, hidden}, there: tuple) -> {tok, hidden}:
    return flatten(unflatten(x, hidden, to=(head, hd), sizes=there), (head, hd), to=hidden)


@pytest.mark.parametrize("sizes", [(4, 2), (4, ...), (..., 2)])
def test_the_axis_that_was_there(sizes):
    assert "head, hd -> hidden)" in text_of(there_and_back, {"tok": 4, "hidden": 8}, there=sizes)


@pytest.mark.parametrize(
    "sizes, why",
    [
        ((4, 3), "`hidden` has the size 8, which is not the product"),
        ((3, ...), "not the product"),
        ((..., ...), "only one size"),
        ((0, 8), "a number from 1"),
        ((8,), "one entry for each of the 2 new axes"),
    ],
)
def test_sizes_that_do_not_fit(sizes, why):
    fails(why, f=there_and_back, sizes={"tok": 4, "hidden": 8}, there=sizes)


def best_of[tok, hidden, best](x: {tok, hidden}, k: int) -> {tok}:
    v, i = topk(x, over=hidden, k=k, to=best)
    return dot(v, softmax(v, over=best), over=best)


def test_topk():
    assert "v, i = topk(x, over=hidden, k=best:2)" in text_of(best_of, {"tok": 8, "hidden": 4}, warnings=["nothing reads `i`"], k=2)


def ordered[tok, hidden, best](x: {tok, hidden}, both: bool):
    y = sort(sort(x, over=tok), over=hidden)
    return best_of(y, 2) if both else y


SORT = "op sort x{*, over} -> {*, over} whole over\n"


@pytest.mark.parametrize("both", [False, True])
def test_op_lines(both):
    # once, however often it is called, also in a function; and only for what this model calls
    t = text_of(ordered, {"tok": 8, "hidden": 4}, warnings=["nothing reads `best_of_i`"] if both else (), both=both)
    assert t.startswith(f"dim tok:8, hidden:4\n\n{SORT}\n")
    assert t.count("op ") == 1


def test_no_op_line_for_a_standard_operation():
    assert "op " not in text_of(own_softmax)


def normed[tok, hidden](x: {tok, hidden}, eps: float):
    return rmsnorm(x, over=hidden, eps=eps)


def normed_as_usual[tok, hidden](x: {tok, hidden}):
    return rmsnorm(x, over=hidden)


@pytest.mark.parametrize(
    "eps, text", [(1e-5, "1e-5"), (1e-6, "1e-6"), (0.5, "0.5"), (0.001, "1e-3"), (0, "0"), (-0.0, "0"), (1, "1"), (1e-300, "1e-300")]
)
def test_a_number(eps, text):
    assert f"return rmsnorm(x, over=hidden, eps={text})" in text_of(normed, eps=eps)


def test_the_usual_number():
    assert "return rmsnorm(x, over=hidden)\n" in text_of(normed_as_usual)
    # what Python shows is what Rust takes
    usual = inspect.signature(rmsnorm).parameters["eps"].default
    flat = lambda t: _native.flatten(t)[0].replace("normed_as_usual", "normed")
    assert flat(text_of(normed_as_usual)) == flat(text_of(normed, eps=usual))


def angles[tok, hidden](pos: {tok}, freq: {hidden}):
    return outer(pos, freq)


def pairs[tok, hidden, ffn](x: {tok, hidden}, y: {tok, ffn}) -> {tok, hidden, ffn}:
    return outer(x, y)


def test_outer():
    assert "return outer(pos, freq)" in text_of(angles)
    # matching along tok, which the result has once
    assert "return outer(x, y)" in text_of(pairs)


def rope[tok, hd, r, j](x: {tok, hd}, *, step: float):
    y = unflatten(x, hd, to=(r, j), sizes=(2, ...))
    z = unflatten(rotate_half(x, axis=hd), hd, to=(r, j), sizes=(2, ...))
    freq = exp(convert(position(j), to=f32) * -step)
    angle = outer(convert(position(tok), to=f32), freq)
    return flatten(y * cos(angle) + z * sin(angle), (r, j), to=hd)


def test_positions():
    text = text_of(rope, {"tok": 4, "hd": 8}, step=math.log(10000) / 4)
    assert "freq = exp(convert(position(j), to=f32) * -2.302585092994046)" in text
    assert "angle = outer(convert(position(tok), to=f32), freq)" in text


def numbers[tok, hidden](x: {tok, hidden}, *, size: int):
    a = x * size**-0.5 - 1
    b = 2 * (a + x) * 0.5 / (x - a)
    return 1 - -(a - (b - x))


def test_numbers():
    text = text_of(numbers, size=16)
    assert "x * 0.25 - 1" in text and "2 * (a + x) * 0.5 / (x - a)" in text and "1 - (a - (b - x)) * -1" in text
    assert "= x ⊙ 0.25" in _native.flatten(text)[0]


def sums[tok, hidden](x: {tok, hidden}):
    return ops.sum(x * ops.sum(x, over=hidden), over=tok)


def test_sums():
    text = text_of(sums)
    assert "return sum(x * sum(x, over=hidden), over=tok)" in text
    assert "sum over hidden (x)" in _native.flatten(text)[0]


def largest[tok, hidden](x: {tok, hidden}):
    return x / amax(x, over=hidden)


def test_largest():
    text = text_of(largest)
    assert "return x / amax(x, over=hidden)" in text
    assert "amax over hidden (x)" in _native.flatten(text)[0]


def extremes[tok, hidden](x: {tok, hidden}, w: {hidden}, *, least: float):
    return minimum(2, sqrt(maximum(x, w)) + maximum(x * 2, least))


def test_extremes():
    text = text_of(extremes, least=1e-6)
    assert "return minimum(2, sqrt(maximum(x, w)) + maximum(x * 2, 1e-6))" in text
    flat = _native.flatten(text)[0]
    assert "clamp_min(mul, by=1e-6)" in flat and "clamp_max(add, by=2)" in flat


def softplus[tok, hidden](x: {tok, hidden}):
    return maximum(x, 0) + log(exp(maximum(x, x * -1) * -1) + 1)


def test_logarithm():
    text = text_of(softplus)
    assert "log(exp(maximum(x, x * -1) * -1) + 1)" in text
    assert "log = log(add)" in _native.flatten(text)[0]


def exact_gelu[tok, hidden](x: {tok, hidden}):
    return x * (erf(x * 0.7071067811865476) + 1) * 0.5


def test_error_function():
    text = text_of(exact_gelu)
    assert "return x * (erf(x * 0.7071067811865476) + 1) * 0.5" in text
    assert "erf = erf(mul)" in _native.flatten(text)[0]


def bounded[tok, hidden](x: {tok, hidden}, *, low: float):
    inf = math.inf
    return maximum(x, low) + minimum(x, inf) + (x - inf)


def test_infinity():
    text = text_of(bounded, low=float("-inf"))
    assert "return maximum(x, -inf) + minimum(x, inf) + (x - inf)" in text
    assert "clamp_min(x, by=-inf)" in _native.flatten(text)[0]


def times[tok, hidden](x: {tok, hidden}, *, by: float):
    return x * by


def called_inf[tok, hidden](inf: {tok, hidden}):
    return maximum(inf, -math.inf)


def test_where_infinity_cannot_be():
    fails("a tensor cannot be multiplied by infinity", f=times, by=-math.inf)
    fails("a tensor or a number is needed here", f=times, by=math.nan)
    fails("`inf` is a tensor in this function", f=called_inf)


@pytest.mark.parametrize("eps", [-1e-5, math.nan, math.inf, 10**400, True, "1e-5", None])
def test_what_is_no_such_number(eps):
    fails("`eps` has to be a number that is at least 0, such as 1e-5, not ", f=normed, eps=eps)


def own_softmax[tok, hidden](x: {tok, hidden}):
    return softmax(parts.softmax(x), over=hidden)


def own_window[tok, hidden](x: {tok, hidden}):
    return parts.window(x)


def test_a_function_with_the_name_of_a_word():
    assert "return window_(x)" in text_of(own_window)


def test_an_operation_keeps_its_name():
    t = text_of(own_softmax)
    assert "softmax_(x):\n  return softmax(x, over=hidden)" in t
    assert "return softmax(softmax_(x), over=hidden)" in t


# ---------------- mistakes ----------------
# fmt: off


def arguments[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    a = dot(x, p.gat, over=hidden)
#              ^^^^^ `p` has no weight `gat`. It has `gate`, `up`, `down`
#              help: did you mean `gate`?
    b = dot(x, p.gate, over=hiden)
#                           ^^^^^ there is no axis `hiden` in `arguments`
#                           help: did you mean `hidden`?
    c = silu(xx)
#            ^^ there is no `xx`
    d = relu(x)
#       ^^^^ there is no `relu`
#       help: write it as a function: `from moonlet.ops import maximum`, and `def relu(x: {...}) -> {...}: return maximum(x, 0)`
    e = softmax(x, axis=hidden)
#                  ^^^^^^^^^^^ `softmax` does not take `axis`
#                  help: it is called as `softmax(x, over=…)`
    g = dot(x, p.gate)
#       ^^^^^^^^^^^^^^ `dot` needs more: `over`
#       help: it is called as `dot(a, b, over=…)`
    return dot(x, p.gate, over=ffn)
#                              ^^^ there is no axis `ffn` in the left side `{tok, hidden}`


def formulas[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    a = x * p.gate
#       ^^^^^^^^^^ `tok` and `ffn` do not match in `*`
#       | left    {tok, hidden}
#       |          ^^^           not in the right side
#       | right   {hidden, ffn}
#       |                  ^^^   not in the left side
#       help: one side has to have all axes of the other
#       help: to multiply matrices, write `dot(x, p.gate, over=hidden)`. To multiply without a sum, matching along `hidden`, write `outer(x, p.gate)`
    b = x @ p.gate
#       ^^^^^^^^^^ a matrix product needs the axis to sum over
#       help: write `dot(x, p.gate, over=<axis>)`
    c = x * "2"
#           ^^^ a tensor or a number is needed here, but this is '2'
    d = math.inf / x
#       ^^^^^^^^ infinity cannot be divided by a tensor
#       help: infinity can be added to a tensor, and stand in `maximum` and `minimum`
    d = x / 0
#           ^ this would divide by 0
    d = x // 2
#       ^^^^^^ only `+`, `-`, `*` and `/` can be used with tensors
    e = x + p
#           ^ a tensor is needed here, but this is the weights `Mlp`
#           help: it has `gate`, `up`, `down`
    g = sum(x, over=hidden)
#       ^^^^^^^^^^^^^^^^^^^ this `sum` is the one of Python, which does not take `over`
#       help: `from moonlet.ops import sum`
    g = ops.sum(x, over=ffn)
#                       ^^^ there is no axis `ffn` in the value `{tok, hidden}`
    g = maximum(x, p.gate)
#       ^^^^^^^^^^^^^^^^^^ `tok` and `ffn` do not match in `maximum`
#       | left    {tok, hidden}
#       |          ^^^           not in the right side
#       | right   {hidden, ffn}
#       |                  ^^^   not in the left side
#       help: one side has to have all axes of the other
    g = minimum(x, p)
#                  ^ a tensor is needed here, but this is the weights `Mlp`
#                  help: it has `gate`, `up`, `down`
    g = maximum(1, 2)
#       ^^^^^^^^^^^^^ `maximum` needs a tensor, but both are numbers
#       help: for numbers, Python has `max`
    g = maximum(x, "2")
#                  ^^^ a tensor or a number is needed here, but this is '2'
    g = -p
#        ^ a number has to be known when the text is written, but this is the weights `Mlp`
#        help: it can depend on settings, but not on tensors or weights
    return x


def apart[tok, hidden](x: {tok}, w: {hidden}):
    return x * w
#          ^^^^^ `tok` and `hidden` do not match in `*`
#          | left    {tok}
#          |          ^^^      not in the right side
#          | right   {hidden}
#          |          ^^^^^^   not in the left side
#          help: one side has to have all axes of the other
#          help: to multiply each cell of one with each of the other, write `outer(x, w)`. A matrix product, `dot(…, over=<axis>)`, needs an axis that both have


def divided[tok, hidden, k](x: {tok, hidden}):
    a = unflatten(x, hidden, to=(tok, k), sizes=(2, ...))
#                                ^^^ the value has an axis `tok` already
#                                | value   {tok, hidden}
#                                |          ^^^
    a = unflatten(x, hidden, to=(k, k), sizes=(2, ...))
#                                   ^ the value has an axis `k` already
#                                   | value   {tok, hidden, k}
#                                   |                       ^
    a, b = cut(x, hidden, to=(tok, k), sizes=(2, ...))
#                             ^^^ the value has an axis `tok` already
#                             | value   {tok, hidden}
#                             |          ^^^
    a, b = cut(x, hidden, to=(k, k), sizes=(2, ...))
#                                ^ the value has an axis `k` already
#                                | value   {tok, hidden, k}
#                                |                       ^
    return x


def entries[tok, ctx, hidden](x: {tok, hidden}, w: {hidden}, c: {ctx, hidden}, one: {ctx}, y: {tok}, slot: {tok} @ i32, ids: {ctx} @ i32):
    a = put(c, x * w, slot, over=ctx)
#              ^^^^^ the numbers of the entries of `ctx` come first, and then the entries to write, but these are `f32` and `i32`
#              help: write `put(c, slot, x * w, over=ctx)`
    a = put(c, value=slot, index=x, over=ctx)
#                                ^ the numbers of the entries of `ctx` come first, and then the entries to write, but these are `f32` and `i32`
#                                help: write `put(c, slot, x, over=ctx)`
    a = put(one, y, slot, over=ctx)
#                ^ the numbers of the entries of `ctx` come first, and then the entries to write, but these are `f32` and `i32`
#                help: write `put(one, slot, y, over=ctx)`
    a = put(one, dot(x, w, over=hidden), slot, over=ctx)
#                ^^^^^^^^^^^^^^^^^^^^^^ the numbers of the entries of `ctx` come first, and then the entries to write, but these are `f32` and `i32`
#                help: write `put(one, slot, …, over=ctx)`
    a = put(ids, y, slot, over=ctx)
#                ^ these are numbers of entries of `ctx`, so they have to be whole numbers, but are `f32`
#                help: write the element type where they come in, as in `ids: {tok} @ i32`
    a = put(c, w, slot, over=ctx)
#                 ^^^^ the value to write has `tok` instead of `hidden`
#                 | needed   {hidden}
#                 |           ^^^^^^
#                 | given    {tok}
#                 |           ^^^
    return c


def tables[tok, ctx, hidden](x: {tok, hidden}, c: {ctx, hidden}, slot: {tok} @ i32):
    a = take(slot, c, over=ctx)
#                          ^^^ there is no axis `ctx` in the table `{tok}`
#                          help: the table comes first: write `take(c, slot, over=ctx)`
    a = put(slot, c, x, over=ctx)
#                            ^^^ there is no axis `ctx` in the table `{tok}`
#                            help: the table comes first: write `put(c, slot, x, over=ctx)`
    a = take(x, slot, over=ctx)
#                          ^^^ there is no axis `ctx` in the table `{tok, hidden}`
    return c


def windows[tok, hidden, out, k, j](x: {tok, hidden}, w: {hidden, k}):
    a = window(x, tok, to=out, size=4)
#                         ^^^ `window` makes two axes: that of the windows, and that of the entries of each
#                         help: write `to=(tok, k)`
    a = window(x, tok, to=(tok, k))
#                          ^^^ there are 6 windows on `tok`, which has 9 entries
#                          help: for as many windows as entries, without a stride, `before` and `after` have to be 3 together. Or give the windows an axis of their own
    a = window(x, tok, to=(out, k), size=3)
#                               ^ `k` has the size 4, but here it would have 3
    a = window(x, tok, to=(out, j))
#                               ^ `window` has to know how many entries `j` has
#                               help: write `size=<number>`
    a = window(x, tok, to=(out, j), size=0)
#                                        ^ `size` has to be a number from 1, not `0`
    a = window(x, tok, to=(out, j), size=2, stride=1.5)
#                                                  ^^^ `stride` has to be a number from 1, not `1.5`
    a = window(x, tok, to=(out, k), dilation=3)
#                 ^^^ no window of 10 entries fits on `tok`, which has 9 and 0 around them
    a = window(x, tok, to=(out, hidden))
#                               ^^^^^^ the value has an axis `hidden` already
#                               | value   {tok, hidden}
#                               |               ^^^^^^
    a = window(x, tok, to=(hidden, k))
#                          ^^^^^^ the value has an axis `hidden` already
#                          | value   {tok, hidden}
#                          |               ^^^^^^
    a = window(x, tok, to=(k, k))
#                             ^ the entries of a window need an axis of their own, and `k` is that of the windows
    a = window(x, k, to=(out, k))
#                 ^ there is no axis `k` in the value `{tok, hidden}`
    a = window(x, tok, to=(tok, k), stride=2)
#                          ^^^ there are 3 windows on `tok`, which has 9 entries
#                          help: for as many windows as entries, without a stride, `before` and `after` have to be 3 together. Or give the windows an axis of their own
    return x


# fmt: on


def test_mistakes(mistakes):
    sizes = {"sizes": {"tok": 4, "ctx": 9, "hidden": 3}}
    windowed = {"sizes": {"tok": 9, "hidden": 5, "k": 4}}
    halves = {"sizes": {"tok": 4, "hidden": 4}}
    mistakes({arguments: {}, formulas: {}, apart: {}, divided: halves, entries: sizes, tables: sizes, windows: windowed})
