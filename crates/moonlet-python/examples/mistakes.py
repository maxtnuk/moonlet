from moonlet import ModelError, Params, build, dot, silu, softmax


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)


def model[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = mlp(x)
    z = softmax(x, over=hiden)
    return x + mlp(x, p)


try:
    build(model, {"tok": 8, "hidden": 4, "ffn": 16})
except ModelError as e:
    print(str(e).strip())
