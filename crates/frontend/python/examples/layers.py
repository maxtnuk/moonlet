"""A model with one layer at the beginning, and three more of the same kind."""

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.weights import Params, Stack


class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    first: Mlp[hidden, ffn]
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return x + dot(silu(dot(x, p.up, over=hidden)), p.down, over=ffn)


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]) -> {tok, hidden}:
    x = mlp(x, p.first)
    for q in p.layers:
        x = mlp(x, q)
    return x


model = build(net, {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3})

if __name__ == "__main__":
    print(model.text, end="")
