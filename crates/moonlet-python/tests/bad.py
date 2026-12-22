"""Models with mistakes. What is said about each is in `bad.txt`, see `show_bad.py`. New ones go to the end, so that the
line numbers of the others stay."""

from moonlet import Params, Stack, dot, silu, softmax


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)


def called[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = mlp(x)
    z = mlp(dot(x, p.gate, over=hidden), p)
    return x + mlp(x, p)


def local_name[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    mlp = mlp(x, p)
    return mlp


def names[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    a = dot(x, p.gat, over=hidden)
    b = dot(x, p.gate, over=hiden)
    c = silu(xx)
    d = relu(x)
    e = softmax(x, axis=hidden)
    g = dot(x, p.gate)
    return dot(x, p.gate, over=ffn)


def products[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    a = x * p.gate
    b = x @ p.gate
    c = x * 0.5
    d = x - x
    e = x + p
    g = -x
    return x


def grammar[tok, hidden](x: {tok, hidden}, big: bool):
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


def reserved[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], where: {tok}):
    params = dot(x, p.gate, over=hidden)
    return dot(params, p.down, over=ffn)


# ---------------- sizes and shapes ----------------


def missing_size[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def sizes[tok, hidden](x: {tok, hidden}, deep: bool):
    return x


def between[a, b, hidden](x: {a, hidden}, y: {b, hidden}) -> {a, b}:
    return dot(x, y, over=hidden)


def same_axis[tok, hidden](x: {tok, hidden}):
    return between(x, x)


def wide[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return silu(
        dot(x, p.gate, over=hidden)
    )


def checked_result[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    h: {tok, hidden} = dot(x, p.gate, over=hidden)
    y = wide(x, p)
    return x


# ---------------- if and for ----------------


def tensor_condition[tok, hidden](x: {tok, hidden}):
    if x > 0:
        x = silu(x)
    return x


def tensor_loop[tok, hidden](x: {tok, hidden}):
    for i in x:
        x = silu(x)
    return x


CONFIG = {"deep": True}


def outside[tok, hidden](x: {tok, hidden}):
    if CONFIG["deep"]:
        x = silu(x)
    return x


def recursion[tok, hidden](x: {tok, hidden}, n: int):
    if n == 0:
        return x
    return recursion(silu(x), n - 1)


def step[tok, hidden, ffn](p: Mlp[hidden, ffn], x: {tok, hidden}):
    return x + dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    a = p.layers.gate
    b = p.layers[3]
    for q in p.layers:
        x = step(q, x)
    return x


def layers_body[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        h = dot(x, q.gate, over=hidden)
        x = dot(h, q.down, over=ffn)
    return x


def half[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(x, p.gate, over=hidden)


def checked_layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = half(x, q)
    return x


# ---------------- weights that may be missing ----------------


class Block[hidden, ffn](Params):
    mlp: Mlp[hidden, ffn]
    extra: Mlp[hidden, ffn] | None


class Pair[hidden, ffn](Params):
    a: Block[hidden, ffn]
    b: Block[hidden, ffn]


def optional[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    if p.a.extra is not None:
        x = dot(dot(x, p.a.extra.gate, over=hidden), p.a.extra.down, over=ffn)
    return x


def optional_differs[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    return dot(dot(x, p.a.extra.gate, over=hidden), p.b.mlp.down, over=ffn)
