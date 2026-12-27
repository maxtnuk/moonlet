"""Classes of weights."""

import pytest
from helpers import text_of
from models import Mlp

from moonlet.ops import dot
from moonlet.weights import Params

# fmt: off


class Block[hidden, ffn](Params):
    mlp: Mlp[hidden, ffn]
    extra: Mlp[hidden, ffn] | None
#   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the model reads `extra` in `p.a`, but not in `p.b`, so `Block` would have two meanings
#   help: write two classes


class Pair[hidden, ffn](Params):
    a: Block[hidden, ffn]
    b: Block[hidden, ffn]


# fmt: on


def test_they_cannot_be_made():
    with pytest.raises(TypeError, match="Give the function"):
        Mlp()


# ---------------- weights that may be missing ----------------


def reads_extra[tok, hidden, ffn](x: {tok, hidden}, p: Block[hidden, ffn], extra: bool):
    q = p.extra if extra else p.mlp
    return dot(dot(x, q.gate, over=hidden), q.down, over=ffn)


def test_axis_that_is_only_in_the_second_use():
    class P[hidden, ffn](Params):
        w: {hidden, ffn}

    def f[tok, hidden, ffn, layer](x: {tok, hidden}, p: P[hidden, ffn], q: P[hidden, layer]):
        return dot(x, p.w, over=hidden), dot(x, q.w, over=hidden)

    text = text_of(f)
    assert text.startswith("dim tok:8, hidden:4, ffn:16, layer:3\n")
    assert "q : P(ffn=layer)" in text


def test_only_what_is_read_is_in_the_text():
    unread = ["nothing reads"]
    assert "extra : Mlp\n" in text_of(reads_extra, warnings=unread, extra=True)
    assert "extra :" not in text_of(reads_extra, warnings=unread, extra=False)


# fmt: off


def condition[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    if p.a.extra is not None:
#      ^^^^^^^^^ a condition has to be known when the text is written, but this is the weights `Mlp`
#      help: it can depend on settings, but not on tensors or weights
        x = dot(dot(x, p.a.extra.gate, over=hidden), p.a.extra.down, over=ffn)
    return x


def only_in_one[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    return dot(dot(x, p.a.extra.gate, over=hidden), p.b.mlp.down, over=ffn)


# fmt: on


def test_mistakes(mistakes):
    mistakes({condition: {}, only_in_one: {}})
