"""Functions for the tests that come from another file, with names that are used elsewhere too."""

import functools

from moonlet import ops
from moonlet.ops import dot, silu
from moonlet.weights import Params


class Mlp[hidden, wide](Params):
    w: {hidden, wide}
    back: {wide, hidden}


def mlp[tok, hidden, wide](x: {tok, hidden}, p: Mlp[hidden, wide]) -> {tok, hidden}:
    return dot(silu(dot(x, p.w, over=hidden)), p.back, over=wide)


def register(f):
    f.registered = True
    return f


def logged(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


@register
def kept[tok, hidden](x: {tok, hidden}):
    return silu(x)


@logged
def wrapped[tok, hidden](x: {tok, hidden}):
    return silu(x)


def scaled(rounds, label="a"):
    def inner[tok, hidden](x: {tok, hidden}):
        for i in range(rounds):
            x = silu(x)
        return x

    return inner


def softmax[tok, hidden](x: {tok, hidden}):
    return ops.softmax(x, over=hidden)


def window[tok, hidden](x: {tok, hidden}):
    return silu(x)
