"""Axes: their sizes, what they are in a call, and shapes that are checked."""

import re

from helpers import fails, text_of
from models import Lin, Mlp, mlp

from moonlet.ops import dot, rename, silu, softmax
from moonlet.weights import Params

# ---------------- in calls ----------------


class Two[hidden, ffn, wide](Params):
    a: Mlp[hidden, ffn]
    b: Mlp[hidden, wide]
    there: Lin[ffn, wide]
    back: Lin[wide, ffn]


def lin[t, a, b](x: {t, a}, p: Lin[a, b]) -> {t, b}:
    return dot(x, p.w, over=a)


def there_and_back[tok, a, b](x: {tok, a}, p: Lin[a, b], q: Lin[b, a]) -> {tok, a}:
    return lin(lin(x, p), q)


def two[tok, hidden, ffn, wide](x: {tok, hidden}, p: Two[hidden, ffn, wide]) -> {tok, hidden}:
    x = x + mlp(x, p.a) + mlp(x, p.b)
    y = dot(x, p.a.gate, over=hidden)
    y = there_and_back(y, p.there, p.back)
    z = there_and_back(lin(y, p.there), p.back, p.there)
    return dot(z, p.b.down, over=wide)


TWO = {"tok": 8, "hidden": 4, "ffn": 16, "wide": 32}


def test_other_axes():
    t = text_of(two, TWO)
    assert "  b     : Mlp(ffn=wide)\n" in t
    assert "  back  : Lin(ffn=wide, wide=ffn)\n" in t
    assert "mlp(x, p.a) + mlp(x, p.b, ffn=wide)" in t
    assert "return lin(lin(x, p), q, wide=ffn, ffn=wide)" in t
    assert "z = there_and_back(lin(y, p.there), p.back, p.there, ffn=wide, wide=ffn)" in t
    assert len(re.findall(r"^there_and_back", t, re.MULTILINE)) == 1


def attend[a, b, t, h](x: {a, h}, y: {b, h}) -> {a, h}:
    k = rename(y, b, to=t)
    return dot(softmax(dot(x, k, over=h), over=t), k, over=t)


def itself[tok, h, t](x: {tok, h}) -> {tok, h}:
    k = rename(x, tok, to=t)
    return dot(softmax(dot(x, k, over=h), over=t), k, over=t)


def attends[t, ctx, h](x: {t, h}, y: {ctx, h}) -> {t, h}:
    x = attend(x, y)
    x = itself(x)
    return attend(x, y)


def test_inner_axes_do_not_collide():
    t = text_of(attends, {"t": 4, "ctx": 9, "h": 3})
    assert "k = rename(y, ctx -> t_2)" in t  # t is an axis of the input
    assert "k = rename(x, t -> t_3)" in t  # t_2 has another size


# ---------------- mistakes in sizes, names and shapes ----------------
# fmt: off


def missing_size[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
#                             ^^^ the axis ffn has no size
#                             help: write build(missing_size, {'ffn': …})
    return dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def sizes[tok, hidden](x: {tok, hidden}, deep: bool):
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ sizes has no axis token
#help: did you mean tok?
#              ^^^^^^ the size of hidden has to be a number from 1, not 0
#                                        ^^^^^^^^^^ the setting deep has no value
#                                        help: write build(sizes, …, deep=…). If it is a tensor, it needs a shape: deep: {…}
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ sizes has no input depp
#help: did you mean deep?
    return x


def reserved[tok, hidden](x: {tok, hidden}, where: {tok}):
#                                           ^^^^^^^^^^^^ 'where' cannot be a name, because it is a word of the logical program
#                                           help: choose another name
    params = silu(x)
    return params


def between[a, b, hidden](x: {a, hidden}, y: {b, hidden}) -> {a, b}:
    return dot(x, y, over=hidden)


def same_axis[tok, hidden](x: {tok, hidden}):
    return between(x, x)
#          ^^^^^^^^^^^^^ the axes a and b of between would both be tok
#          help: rename one of them before the call


def wide[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return silu(
#          ^^^^^ the result of wide should be {tok, hidden}, but is {tok, ffn}
#          in wide, called at: y = wide(x, p)
        dot(x, p.gate, over=hidden)
    )


def checked_result[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    h: {tok, hidden} = dot(x, p.gate, over=hidden)
#   ^ h should be {tok, hidden}, but is {tok, ffn}
    y = wide(x, p)
    return x


# fmt: on


def test_mistakes(mistakes):
    mistakes(
        {
            missing_size: {"sizes": {"tok": 8, "hidden": 4}},
            sizes: {"sizes": {"token": 8, "hidden": 0}, "depp": True},
            reserved: {},
            same_axis: {},
            checked_result: {},
        }
    )


def test_names_of_several_bytes():
    def größer[é, 숨은, ffn](x: {é, 숨은}, 가중치: Lin[숨은, ffn]):
        ü: {é, 숨은} = silu(x) + x; ñ: {é, 숨은} = dot(silu(x), 가중치.w, over=숨은)  # fmt: skip
        return ü

    (p,) = fails(f=größer, sizes={"é": 2, "숨은": 3, "ffn": 4}).problems
    assert p.message == "ñ should be {é, 숨은}, but is {é, ffn}"
    assert (p.place.text[p.place.column - 1 : p.place.end - 1], p.place.text[: p.place.column - 1][-2:]) == ("ñ", "; ")
