"""Models with mistakes. The comments under a line are what is said about it. The test compares them, and
`python tests/bad.py write` writes them again; read them before a commit."""

import re
import sys
from pathlib import Path

from moonlet import ModelError, Params, Stack, build, dot, silu, softmax


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)
#                   ^^^^^^^^^^ * needs one side to have all axes of the other. Left is {tok, hidden}, right is {hidden, ffn}
#                   help: to multiply matrices, write dot(x, p.gate, over=hidden)
#                   in mlp, called at: return x + mlp(x, p)


def called[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = mlp(x)
#       ^^^^^^ mlp needs more: p
#       help: it is called as mlp(x, p)
    z = mlp(dot(x, p.gate, over=hidden), p)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the input x of mlp should be {tok, hidden}, but is {tok, ffn}
    return x + mlp(x, p)


def local_name[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    mlp = mlp(x, p)
#         ^^^ mlp has no value here
#         help: mlp is assigned somewhere in local_name, so in Python it is a local name in all of the function
    return mlp


def names[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    a = dot(x, p.gat, over=hidden)
#              ^^^^^ p has no weight gat. It has gate, down
#              help: did you mean gate?
    b = dot(x, p.gate, over=hiden)
#                           ^^^^^ there is no axis hiden in names
#                           help: did you mean hidden?
    c = silu(xx)
#            ^^ there is no xx
    d = relu(x)
#       ^^^^ there is no relu
    e = softmax(x, axis=hidden)
#                  ^^^^^^^^^^^ softmax does not take axis
#                  help: it is called as softmax(x, over=…)
    g = dot(x, p.gate)
#       ^^^^^^^^^^^^^^ dot needs more: over
#       help: it is called as dot(a, b, over=…)
    return dot(x, p.gate, over=ffn)
#                              ^^^ there is no axis ffn in the left side {tok, hidden}


def products[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    a = x * p.gate
#       ^^^^^^^^^^ * needs one side to have all axes of the other. Left is {tok, hidden}, right is {hidden, ffn}
#       help: to multiply matrices, write dot(x, p.gate, over=hidden)
    b = x @ p.gate
#       ^^^^^^^^^^ a matrix product needs the axis to sum over
#       help: write dot(x, p.gate, over=<axis>)
    c = x * 0.5
#           ^^^ a tensor is needed here, but this is 0.5
#           help: a formula cannot have constants yet
    d = x - x
#       ^^^^^ there is no subtraction or division yet
    e = x + p
#           ^ a tensor is needed here, but this is the weights Mlp
#           help: it has gate, down
    g = -x
#       ^^ there is no subtraction yet
    return x


def grammar[tok, hidden](x: {tok, hidden}, big: bool):
    x += x
#   ^^^^^^ += and the like cannot be used
#   help: write x = x + y
    print(x)
#   ^^^^^^^^ this line has no effect on the model: its value is not used
#   help: only assignments, return, if and for can be lines of a model function
    y = [silu(x) for i in range(2)]
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^ a list with for inside cannot be used
#       help: write a for loop
    if big:
        while True:
#       ^^^^^^^^^^^ while cannot be used
#       help: write a for loop over range(…) or over the layers
            break
    assert big
#   ^^^^^^^^^^ assert cannot be used
#   help: check settings before calling build
    x.data = x
#   ^^^^^^ only names can be assigned to
#   help: values do not change. To replace entries of a tensor, use put
    a = b = x
#   ^^^^^^^^^ a = b = … cannot be used
#   help: write one line for each name
    return x


def reserved[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], where: {tok}):
#                                                                     ^^^^^^^^^^^^ 'where' cannot be a name, because it is a word of the logical program
#                                                                     help: choose another name
    params = dot(x, p.gate, over=hidden)
    return dot(params, p.down, over=ffn)


# ---------------- sizes and shapes ----------------


def missing_size[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
#                             ^^^ the axis ffn has no size
#                             help: write build(missing_size, {'ffn': …})
    return dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def sizes[tok, hidden](x: {tok, hidden}, deep: bool):
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ sizes has no axis token
#help: did you mean tok?
#              ^^^^^^ the size of hidden has to be a number from 1, not 0
#                                        ^^^^^^^^^^ the setting deep has no value
#                                        help: write build(sizes, …, deep=…). If it is a tensor, it needs a shape: deep: {…}
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ sizes has no input depp
#help: did you mean deep?
    return x


def between[a, b, hidden](x: {a, hidden}, y: {b, hidden}) -> {a, b}:
    return dot(x, y, over=hidden)


def same_axis[tok, hidden](x: {tok, hidden}):
    return between(x, x)
#          ^^^^^^^^^^^^^ the axes a and b of between would both be tok
#          help: rename one of them before the call


def wide[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return silu(
#          ^^^^^ the result of wide should be {tok, hidden}, but is {tok, ffn}
#          in wide, called at: y = wide(x, p)
#          in wide, called in y = wide(x, p)
        dot(x, p.gate, over=hidden)
    )


def checked_result[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    h: {tok, hidden} = dot(x, p.gate, over=hidden)
#   ^ h should be {tok, hidden}, but is {tok, ffn}
    y = wide(x, p)
    return x


# ---------------- if and for ----------------


def tensor_condition[tok, hidden](x: {tok, hidden}):
    if x > 0:
#      ^ a condition has to be known when the text is written, but this is a tensor {tok, hidden}
#      help: it can depend on settings, but not on tensors or weights
        x = silu(x)
    return x


def tensor_loop[tok, hidden](x: {tok, hidden}):
    for i in x:
#            ^ a loop needs a Stack or something known now, but this is a tensor {tok, hidden}
#            help: the number of rounds cannot depend on a tensor
        x = silu(x)
    return x


CONFIG = {"deep": True}


def outside[tok, hidden](x: {tok, hidden}):
    if CONFIG["deep"]:
#      ^^^^^^ CONFIG comes from outside of outside and can change: it is a dict
#      help: pass it as an argument, or make it a frozen dataclass or a tuple
        x = silu(x)
    return x


def recursion[tok, hidden](x: {tok, hidden}, n: int):
    if n == 0:
        return x
    return recursion(silu(x), n - 1)
#          ^^^^^^^^^^^^^^^^^^^^^^^^^ recursion calls itself
#          help: a model function cannot do that. For layers, write a for loop


def step[tok, hidden, ffn](p: Mlp[hidden, ffn], x: {tok, hidden}):
    return x + dot(dot(x, p.gate, over=hidden), p.down, over=ffn)


def layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    a = p.layers.gate
#       ^^^^^^^^^^^^^ this is a stack of Mlp, one for each layer, so it has no gate
#       help: select one with [number], or write for … in …:
    b = p.layers[3]
#                ^ layer has the entries 0 to 2, so there is no 3
    for q in p.layers:
        x = step(q, x)
#           ^^^^^^^^^^ x goes from layer to layer, so step has to get it first and return it
#           help: write x = block(x, p, …), with what goes from layer to layer first
    return x


def layers_body[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        h = dot(x, q.gate, over=hidden)
        x = dot(h, q.down, over=ffn)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ a loop over layers has to be one call of a function
#       help: put the lines in a function, and write x = block(x, p, …), with what goes from layer to layer first
#       help: or write out the layers: for i in range(len(p.layers)):
    return x


def half[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(x, p.gate, over=hidden)


def checked_layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = half(x, q)
#       ^^^^^^^^^^^^^^ what half returns for the next layer should be {tok, hidden}, but is {tok, ffn}
    return x


# ---------------- weights that may be missing ----------------


class Block[hidden, ffn](Params):
    mlp: Mlp[hidden, ffn]
    extra: Mlp[hidden, ffn] | None
#   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the model reads extra in p.a, but not in p.b, so Block would have two meanings
#   help: write two classes


class Pair[hidden, ffn](Params):
    a: Block[hidden, ffn]
    b: Block[hidden, ffn]


def optional[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    if p.a.extra is not None:
#      ^^^^^^^^^ a condition has to be known when the text is written, but this is the weights Mlp
#      help: it can depend on settings, but not on tensors or weights
        x = dot(dot(x, p.a.extra.gate, over=hidden), p.a.extra.down, over=ffn)
    return x


def optional_differs[tok, hidden, ffn](x: {tok, hidden}, p: Pair[hidden, ffn]):
    return dot(dot(x, p.a.extra.gate, over=hidden), p.b.mlp.down, over=ffn)


# ---------------- what is said about them ----------------


SIZES = {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3}

# the settings of each, and its sizes if they are not SIZES
MODELS = {
    called: {},
    local_name: {},
    names: {},
    products: {},
    grammar: {"big": False},
    reserved: {},
    missing_size: {"sizes": {"tok": 8, "hidden": 4}},
    sizes: {"sizes": {"token": 8, "hidden": 0}, "depp": True},
    same_axis: {},
    checked_result: {},
    tensor_condition: {},
    tensor_loop: {},
    outside: {},
    recursion: {"n": 3},
    layers: {},
    layers_body: {},
    checked_layers: {},
    optional: {},
    optional_differs: {},
}


def mistakes(model) -> ModelError:
    settings = dict(MODELS[model])
    sizes = settings.pop("sizes", None) or {str(a): SIZES[str(a)] for a in model.__type_params__}
    try:
        build(model, sizes, **settings).check()
    except ModelError as e:
        return e
    raise AssertionError(f"no mistake was found in {model.__name__}")


def with_comments(text: str) -> str:
    """The text of this file, with the comments that belong under its lines."""
    said = {}
    for model in MODELS:
        for p in mistakes(model).problems:
            # a mistake at the very beginning of a line leaves room for the #
            column = max(p.place.column, 2)
            lines = ["^" * (p.place.end - column) + " " + p.message]
            lines += [f"help: {h}" for h in p.help]
            lines += [f"in {name}, called at: {at.text.strip()}" for name, at in p.calls]
            said.setdefault(p.place.line, []).extend("#" + " " * (column - 2) + l for l in lines)
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        if not re.match(r"# *(\^+|help:|in \w+, called at:) ", line):
            out.append(line)
        out += said.get(n, [])
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        file = Path(__file__)
        file.write_text(with_comments(file.read_text(encoding="utf-8")), encoding="utf-8")
    else:
        print(str(mistakes(globals()[sys.argv[1]])).strip())
