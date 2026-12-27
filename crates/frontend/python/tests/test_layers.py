"""Stacks of weights, and loops over layers, which stay loops in the text."""

import re
import types

import llama
import pytest
from helpers import SIZES, body, sizes_of, text_of
from models import Mlp, Net, mlp, step

from moonlet import layers, ops
from moonlet.errors import ModelError
from moonlet.layers import Block
from moonlet.model import build
from moonlet.ops import dot
from moonlet.weights import Stack

# ---------------- loops ----------------


def loops[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer], n: int):
    for q in p.layers[:n]:
        x = step(x, q)
    for i in range(n, len(p.layers)):
        if i % 2:
            x = step(x, p.layers[i])
        else:
            x = mlp(x, p.layers[i])
    for q in p.layers[-1:]:
        x = step(p=q, x=x)
    return x


def test_loops_over_layers_stay():
    assert body(text_of(loops, SIZES | {"layer": 5}, n=2), "loops") == [
        "x = repeat step over layer[0..1] (x, p.layers)",
        "x = mlp(x, p.layers[layer=2])",
        "x = step(x, p.layers[layer=3])",
        "x = mlp(x, p.layers[layer=4])",
        "x = repeat step over layer[4..4] (x, p.layers)",
        "return x",
    ]
    assert "[0." not in text_of(loops, SIZES | {"layer": 5}, n=0)


def one_layer_twice[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    for q in p.layers:
        x = step(x, q, on=False)
    return x


def test_a_setting_makes_two_functions():
    t = text_of(one_layer_twice, warnings=["nothing reads"])
    assert body(t, "one_layer_twice")[:2] == ["x = repeat step over layer (x, p.layers)", "x = repeat step_2 over layer (x, p.layers)"]
    assert body(t, "step_2") == ["return silu(x)"]


def inner_loop[tok, hidden, ffn, layer](x: {tok, hidden}, all: Stack[layer, Mlp[hidden, ffn]]) -> {tok, hidden}:
    for q in all:
        x = step(x, q)
    return x


def stack_as_input[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    x = inner_loop(x, p.layers)
    q = p.layers[1]
    return mlp(x, q)


def test_stack_as_input():
    t = text_of(stack_as_input)
    assert body(t, "inner_loop") == ["x = repeat step over layer (x, all)", "return x"]
    assert body(t, "stack_as_input") == ["x = inner_loop(x, p.layers)", "q = p.layers[layer=1]", "return mlp(x, q)"]


# fmt: off


def weights_first[tok, hidden, ffn](p: Mlp[hidden, ffn], x: {tok, hidden}):
    return x + dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def stacks[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    a = p.layers.gate
#       ^^^^^^^^^^^^^ this is a stack of `Mlp`, one for each `layer`, so it has no `gate`
#       help: select one with `[number]`, or write `for … in …:`
    b = p.layers[3]
#                ^ `layer` has the entries 0 to 2, so there is no `3`
    for q in p.layers:
        x = weights_first(q, x)
#           ^^^^^^^^^^^^^^^^^^^ `x` goes from layer to layer, so `weights_first` has to get it first and return it
#           help: write `x = block(x, p, …)`, with what goes from layer to layer first
    return x


def several_lines[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        h = dot(x, q.gate, over=hidden)
        x = dot(h, q.down, over=ffn)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ a loop over layers has to be one call of a function
#       help: put the lines in a function, and write `x = block(x, p, …)`, with what goes from layer to layer first
#       help: or write out the layers: `for i in range(len(p.layers)):`
    return x


def half[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(x, p.gate, over=hidden)


def other_shape[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = half(x, q)
#       ^^^^^^^^^^^^^^ what `half` returns for the next layer has `ffn` instead of `hidden`
#       | got        {tok, hidden}
#       |                  ^^^^^^
#       | returned   {tok, ffn}
#       |                  ^^^
    return x


def one_name[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for x in p.layers:
#       ^ `x` is the layer, and also what goes from layer to layer
#       help: give one of them another name
        x = step(x, x)
    return x


# fmt: on


def test_build_alone_compares_the_layers():
    with pytest.raises(ModelError, match="what `half` returns for the next layer has `ffn`"):
        build(other_shape, sizes_of(other_shape))


def test_mistakes(mistakes):
    mistakes({stacks: {}, several_lines: {}, other_shape: {}, one_name: {}})


# ---------------- moonlet.layers ----------------


def small_eps[tok, hidden, kv, g, hd, ffn](x: {tok, hidden}, p: Block[hidden, kv, g, hd, ffn], cos: {tok, hd}, sin: {tok, hd}):
    return layers.block(x, p, cos, sin, causal=True, scale=0.5, eps=1e-6)


def test_they_are_not_called_like_operations():
    here = {n for n, v in vars(layers).items() if isinstance(v, types.FunctionType) and v.__module__ == layers.__name__}
    assert here == {n for n in layers.__all__ if n.islower()}
    assert here & {*ops.__all__} == set()
    # the `eps` that `block` is given gets to all norms
    t = text_of(small_eps, {n: size for n, size in llama.SIZES.items() if n not in ("vocab", "layer")})
    assert t.count("eps=1e-6") == 1 and "eps=1e-5" not in t
    # the example has all of them, so they are checked too
    written = set(re.findall(r"^(\w+)\(", text_of(llama.model, llama.SIZES), re.MULTILINE))
    assert written == here | {"model"}
