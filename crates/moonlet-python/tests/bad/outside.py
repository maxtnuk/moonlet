from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


CONFIG = {"deep": True}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    if CONFIG["deep"]:
        x = silu(x)
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
