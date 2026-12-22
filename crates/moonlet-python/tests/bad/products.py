from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    a = x * p.gate
    b = x @ p.gate
    c = x * 0.5
    d = x - x
    e = x + p
    g = -x
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
