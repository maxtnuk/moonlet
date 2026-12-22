from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def between[a, b, hidden](x: {a, hidden}, y: {b, hidden}) -> {a, b}:
    return dot(x, y, over=hidden)


def f[tok, hidden](x: {tok, hidden}):
    return between(x, x)


MODEL = f, {"tok": 8, "hidden": 4}
