from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = mlp(x)
    z = mlp(dot(x, p.gate, over=hidden), p)
    return x + mlp(x, p)


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
