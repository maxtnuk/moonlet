from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(dot(x, p.gate, over=hidden)), p.down, over=ffn)


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    mlp = mlp(x, p)
    return mlp


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
