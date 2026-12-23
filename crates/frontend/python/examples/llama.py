"""Llama 3 8B with small sizes, from the layers that come with the package."""

from moonlet.dtypes import i32
from moonlet.layers import Block, block, norm
from moonlet.model import build
from moonlet.ops import dot, take
from moonlet.weights import Params, Stack

SIZES = {"tok": 4, "hidden": 16, "kv": 8, "g": 4, "hd": 4, "ffn": 32, "vocab": 32, "layer": 32}


class Llama[vocab, hidden, kv, g, hd, ffn, layer](Params):
    embed: {vocab, hidden}
    layers: Stack[layer, Block[hidden, kv, g, hd, ffn]]
    norm: {hidden}
    lm_head: {hidden, vocab}


def model[tok, hidden, kv, g, hd, ffn, vocab, layer](
    ids: {tok} @ i32, p: Llama[vocab, hidden, kv, g, hd, ffn, layer], cos: {tok, hd}, sin: {tok, hd}, *, causal: bool = True
) -> {tok, vocab}:
    x = take(p.embed, ids, over=vocab)
    for layer_p in p.layers:
        x = block(x, layer_p, cos, sin, causal=causal)
    return dot(norm(x, p.norm), p.lm_head, over=hidden)


if __name__ == "__main__":
    print(build(model, SIZES).text, end="")
