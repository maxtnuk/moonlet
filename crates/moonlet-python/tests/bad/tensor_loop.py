from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    for i in x:
        x = silu(x)
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
