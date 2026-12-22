from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def step[tok, hidden, ffn](p: Mlp[hidden, ffn], x: {tok, hidden}):
    return x + dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def f[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    a = p.layers.gate
    b = p.layers[3]
    for q in p.layers:
        x = step(q, x)
    return x


def g[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        h = dot(x, q.gate, over=hidden)
        x = dot(h, q.down, over=ffn)
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3}
