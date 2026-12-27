"""Functions of a model: calls, names, and what they use from outside."""

import dataclasses

import parts
import pytest
from helpers import body, fails, text_of
from models import Mlp, mlp

from moonlet.model import Model
from moonlet.ops import dot, silu

# ---------------- calls ----------------


def two_files[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], q: parts.Mlp[hidden, ffn]):
    return mlp(x, p) + parts.mlp(x, q)


def test_same_names_in_two_files():
    t = text_of(two_files)
    assert "q : Mlp_2" in t
    assert "return mlp(x, p) + mlp_2(x, q)" in t
    assert "params Mlp_2:\n  w    : {hidden, ffn}" in t


def test_decorators():
    # the function is what counts: one that a decorator gives back as it is can be read
    assert "return silu(x)" in text_of(parts.kept)
    fails("`*` and `**` cannot be used in the head", "decorator", f=parts.wrapped)


# fmt: off


def product[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)
#                   ^^^^^^^^^^ `tok` and `ffn` do not match in `*`
#                   | left    {tok, hidden}
#                   |          ^^^           not in the right side
#                   | right   {hidden, ffn}
#                   |                  ^^^   not in the left side
#                   help: one side has to have all axes of the other
#                   help: to multiply matrices, write `dot(x, p.gate, over=hidden)`. To multiply without a sum, matching along `hidden`, write `outer(x, p.gate)`
#                   in product, called at: return x + product(x, p)


def called[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = product(x)
#       ^^^^^^^^^^ `product` needs more: `p`
#       help: it is called as `product(x, p)`
    z = product(dot(x, p.gate, over=hidden), p)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the input `x` of `product` has `ffn` instead of `hidden`
#       | declared   {tok, hidden}
#       |                  ^^^^^^
#       | given      {tok, ffn}
#       |                  ^^^
    return x + product(x, p)


def local_name[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    product = product(x, p)
#             ^^^^^^^ `product` has no value here
#             help: `product` is assigned somewhere in `local_name`, so in Python it is a local name in all of the function
    return product


def recursion[tok, hidden](x: {tok, hidden}, n: int):
    if n == 0:
        return x
    return recursion(silu(x), n - 1)
#          ^^^^^^^^^^^^^^^^^^^^^^^^^ `recursion` calls itself
#          help: a model function cannot do that. For layers, write a `for` loop


def three[a, b, c](x: {a, b, c}, y: {a, b, c}):
    return x + y


def one_each[n](x: {n}, w: {n, ...}):
    return x


def by_weights[a, b](x: {a, b}, p: Mlp[a, b]):
    return dot(x, p.gate, over=(a, b))


def one_axis_for_both[tok, hidden](x: {tok, hidden}, p: Mlp[hidden, hidden]):
    return by_weights(x, p)
#          ^^^^^^^^^^^^^^^^ `a` and `b` of the input `x` of `by_weights` would both be `hidden`
#          | declared   {a, b}
#          |             ^  ^
#          | given      {tok, hidden}
#          |                  ^^^^^^
#          help: `a` is `hidden` here, `b` is `hidden` here


def shapes_of_inputs[tok, hidden, ffn](x: {tok, hidden}, y: {tok, hidden, ffn}, w: {ffn}):
    a = three(x, y)
#       ^^^^^^^^^^^ the input `x` of `three` has `tok`, `hidden` instead of `a`, `b`, `c`
#       | declared   {a, b, c}
#       |             ^  ^  ^
#       | given      {tok, hidden}
#       |             ^^^  ^^^^^^
    b = one_each(y, w)
#       ^^^^^^^^^^^^^^ the input `x` of `one_each` has `tok`, `hidden`, `ffn` instead of `n`
#       | declared   {n}
#       |             ^
#       | given      {tok, hidden, ffn}
#       |             ^^^  ^^^^^^  ^^^
    c = one_each(w, x)
#       ^^^^^^^^^^^^^^ the input `w` of `one_each` has no axis `n`
#       | declared   {n, ...}
#       |             ^
#       | given      {tok, hidden}
#       help: `n` is `ffn` here
    return y


# fmt: on


def test_mistakes_in_calls(mistakes):
    mistakes(
        {called: {}, one_axis_for_both: {}, shapes_of_inputs: {}, local_name: {}, recursion: {"n": 3}, outside: {}, changing_default: {}}
    )


# ---------------- from outside ----------------


ROUNDS = 2
CONFIG = {"deep": True}


def from_outside[tok, hidden](x: {tok, hidden}):
    for i in range(ROUNDS):
        x = silu(x)
    return x


def test_from_outside():
    assert body(text_of(from_outside), "from_outside") == ["x = silu(x)"] * 2 + ["return x"]


def test_from_the_function_around():
    assert body(text_of(parts.scaled(3)), "inner") == ["x = silu(x)"] * 3 + ["return x"]
    fails("`rounds` comes from outside of `inner` and can change", f=parts.scaled([3]))


# fmt: off


def outside[tok, hidden](x: {tok, hidden}):
    if CONFIG["deep"]:
#      ^^^^^^ `CONFIG` comes from outside of `outside` and can change: it is a `dict`
#      help: pass it as an argument, or make it a frozen dataclass or a tuple
        x = silu(x)
    return x


def changing_default[tok, hidden](x: {tok, hidden}, sizes=[1]):
#                                                   ^^^^^ the default of `sizes` can change: it is a `list`
#                                                   help: use a tuple or a frozen dataclass
    return x


# fmt: on


def test_a_default_that_is_not_used():
    assert "return x" in Model(changing_default, {"tok": 8, "hidden": 4}, sizes=[2]).text


def test_a_finished_model_cannot_change():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Model(from_outside, {"tok": 8, "hidden": 4}).text = ""
