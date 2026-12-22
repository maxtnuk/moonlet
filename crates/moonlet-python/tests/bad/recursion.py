from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], n: int):
    if n == 0:
        return x
    return f(silu(x), p, n - 1)


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}, {"n": 3}
