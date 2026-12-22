"""Weights and functions that the tests of several subjects use."""

from moonlet.ops import dot, silu
from moonlet.weights import Params, Stack


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


class Lin[a, b](Params):
    w: {a, b}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    """Text at the beginning is left out."""
    h = silu(dot(x, p.gate, over=hidden)) * dot(x, p.up, over=hidden)
    return dot(h, p.down, over=ffn)


def step[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], on: bool = True) -> {tok, hidden}:
    return x + mlp(x, p) if on else silu(x)
