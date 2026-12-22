from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


class Block[hidden, ffn](Params):
    mlp: Mlp[hidden, ffn]
    extra: Mlp[hidden, ffn] | None


class Net[hidden, ffn](Params):
    a: Block[hidden, ffn]
    b: Block[hidden, ffn]


def f[tok, hidden, ffn](x: {tok, hidden}, p: Net[hidden, ffn]):
    if p.a.extra is not None:
        x = dot(dot(x, p.a.extra.gate, over=hidden), p.a.extra.down, over=ffn)
    return x


def g[tok, hidden, ffn](x: {tok, hidden}, p: Net[hidden, ffn]):
    return dot(dot(x, p.a.extra.gate, over=hidden), p.b.mlp.down, over=ffn)


MODEL = g, {"tok": 8, "hidden": 4, "ffn": 16}
