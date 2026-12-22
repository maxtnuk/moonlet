from moonlet import Params, Stack, dot, rename, silu, softmax, take, top_k


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return silu(
        dot(x, p.gate, over=hidden)
    )


def f[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    h: {tok, hidden} = dot(x, p.gate, over=hidden)
    y = mlp(x, p)
    return x


MODEL = f, {"tok": 8, "hidden": 4, "ffn": 16}
