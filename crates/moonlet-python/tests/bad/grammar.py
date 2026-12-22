from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], big: bool):
    x += x
    print(x)
    y = [silu(x) for i in range(2)]
    if big:
        while True:
            break
    assert big
    x.data = x
    a = b = x
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}, {"big": False}
