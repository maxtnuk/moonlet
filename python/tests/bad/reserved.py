from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], where: {tok}):
    params = dot(x, p.gate, over=hidden)
    return dot(params, p.down, over=ffn)


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
