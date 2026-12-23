"""Llama 3 8B with small sizes, from the layers that come with the package."""

import math

from moonlet.dtypes import f32, i32
from moonlet.layers import Block, block, norm
from moonlet.model import build
from moonlet.ops import convert, cos, dot, exp, flatten, outer, position, sin, take, unflatten
from moonlet.weights import Params, Stack

SIZES = {"tok": 4, "hidden": 16, "kv": 8, "g": 4, "hd": 4, "ffn": 32, "vocab": 32, "layer": 32}
SCALE = 1 / math.sqrt(SIZES["hd"])
HALF = SIZES["hd"] // 2
STEP = -math.log(500000) / HALF
"""Entry j of each half of `hd` turns by the angle tok * exp(STEP * j)."""


class Llama[vocab, hidden, kv, g, hd, ffn, layer](Params):
    embed: {vocab, hidden}
    layers: Stack[layer, Block[hidden, kv, g, hd, ffn]]
    norm: {hidden}
    lm_head: {hidden, vocab}


def model[tok, hidden, kv, g, hd, ffn, vocab, layer, r, j](
    ids: {tok} @ i32, p: Llama[vocab, hidden, kv, g, hd, ffn, layer], *, causal: bool = True
) -> {tok, vocab}:
    n = convert(unflatten(position(hd), hd, to=(r, j), sizes=(2, HALF)), to=f32) - convert(position(r), to=f32) * HALF
    angle = outer(convert(position(tok), to=f32), flatten(exp(n * STEP), (r, j), to=hd))
    x = take(p.embed, ids, over=vocab)
    for layer_p in p.layers:
        x = block(x, layer_p, cos(angle), sin(angle), causal=causal, scale=SCALE)
    return dot(norm(x, p.norm), p.lm_head, over=hidden)


if __name__ == "__main__":
    print(build(model, SIZES).text, end="")
