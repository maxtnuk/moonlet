from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    a = dot(x, p.gat, over=hidden)
    b = dot(x, p.gate, over=hiden)
    c = silu(xx)
    d = relu(x)
    e = softmax(x, axis=hidden)
    g = dot(x, p.gate)
    return dot(x, p.gate, over=ffn)


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
