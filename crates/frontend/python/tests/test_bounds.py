"""Axes with an upper bound: their size is known only when the program starts."""

import pytest
from helpers import fails, text_of
from models import Mlp, Net, mlp, step

from moonlet.dtypes import bf16, f32
from moonlet.errors import ModelError
from moonlet.model import Model, UpTo
from moonlet.ops import amax, convert, dot, flatten, rename, rotate_half, silu, softmax, take, unflatten, window
from moonlet.placement import Placement
from moonlet.weights import Stack

SIZES = {"tok": UpTo(10), "hidden": 4, "ffn": 16, "layer": 3}
CHIPS = "level chip device\nlevel node = chip × 4  nvswitch bw=900\n"


def sizes_of(model) -> dict[str, int | UpTo]:
    return {str(a): SIZES[str(a)] for a in model.__type_params__ if str(a) in SIZES}


def test_the_text():
    text = text_of(mlp, sizes_of(mlp))
    assert text.startswith("dim tok:..10, hidden:4, ffn:16\n")
    # nothing else is different
    assert text.replace("tok:..10", "tok:10") == text_of(mlp, sizes_of(mlp) | {"tok": 10})


def attend[tok, hidden, t](x: {tok, hidden}) -> {tok, hidden}:
    s = softmax(dot(x, rename(x, tok, to=t), over=hidden), over=t)
    return dot(s, rename(x, tok, to=t), over=t)


def test_a_new_name_has_the_same_bound():
    m = Model(attend, sizes_of(attend))
    text = Placement(m, CHIPS).compile().text
    assert "{t:..10, hidden:4}" in text
    assert "{tok:..10, t:..10}" in text


def test_divided():
    text = Placement(Model(mlp, sizes_of(mlp)), CHIPS, "place mlp on G:\n  chip: tok\n").compile().text
    assert "load x ← ext → x : {tok:..10▹×4/chip, hidden:4} f32" in text


def typed[tok, hidden, ffn](x: {tok, hidden} @ bf16, w: {hidden, ffn} @ bf16) -> {tok, ffn} @ f32:
    return convert(silu(dot(x, w, over=hidden)), to=f32)


def test_with_element_types():
    text = Placement(Model(typed, sizes_of(typed)), CHIPS, "place typed on G:\n  chip: tok\n").compile().text
    assert "{tok:..10▹×4/chip, ffn:16} bf16" in text
    assert "{tok:..10▹×4/chip, ffn:16} f32" in text


def behind[tok, hidden, k](x: {tok, hidden}) -> {tok, hidden}:
    return amax(window(x, tok, to=(tok, k), size=3, dilation=2, before=4), over=k)


def test_windows_that_end_at_each_entry():
    assert "window(x, tok -> tok, k:3, dilation=2, before=4)" in text_of(behind, sizes_of(behind))
    assert "{tok:..10, hidden:4}" in Placement(Model(behind, sizes_of(behind)), CHIPS).compile().text


def layers[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    return x


def test_layers_with_a_number():
    assert "repeat step over layer" in text_of(layers, sizes_of(layers))


# ---------------- mistakes ----------------
# fmt: off


def no_text[tok, hidden](x: {tok, hidden}):
#           ^^^ the size of `tok` has to be a number from 1, not `'..10'`
#           help: if it differs from run to run, write `UpTo(<the largest size>)`
    return x


def nothing[tok, hidden](x: {tok, hidden}):
#           ^^^ the size of `tok` has to be a number from 1, not `UpTo(max=0)`
    return x


def apart[tok, hidden, a, b](x: {tok, hidden}):
    return unflatten(x, tok, to=(a, b), sizes=(2, ...))
#                       ^^^ `tok` cannot be taken apart: its size is known only when the program starts
#                       help: use another axis, or give `Model` a number for `tok`


def together[tok, hidden, all](x: {tok, hidden}):
    return flatten(x, (tok, hidden), to=all)
#                      ^^^ `tok` cannot be put together with others: its size is known only when the program starts
#                      help: use another axis, or give `Model` a number for `tok`


def ahead[tok, hidden, k](x: {tok, hidden}):
    return window(x, tok, to=(tok, k), size=3, before=1, after=1)
#                    ^^^ the size of `tok` is known only when the program starts, so only windows that end at each entry are possible
#                    help: write `to=(tok, k)`, `before=2`, or give `Model` a number for `tok`


def weights[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[tok, ffn]):
    return dot(x, p.gate, over=tok)


def end[tok, hidden](x: {tok, hidden}):
    return take(x, -1, over=tok)
#                           ^^^ `tok` cannot be read at one entry: its size is known only when the program starts
#                           help: use another axis, or give `Model` a number for `tok`


def loop[tok, hidden, ffn, layer](x: {tok, hidden}, p: Stack[layer, Mlp[hidden, ffn]]):
#                                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the number of layers has to be known when the model is compiled, but the size of `layer` is only bounded: `..3`
#                                                   help: give `Model` a number for `layer`
    for q in p:
        x = step(x, q)
    return x


def count[tok, hidden, ffn, layer](x: {tok, hidden}, p: Stack[layer, Mlp[hidden, ffn]]):
    for i in range(len(p)):
#                  ^^^^^^ the number of layers has to be known when the model is compiled, but `layer` has only an upper bound
#                  help: give `Model` a number for `layer`
        x = mlp(x, p[i])
    return x


def last[tok, hidden, ffn, layer](x: {tok, hidden}, p: Stack[layer, Mlp[hidden, ffn]]):
    return mlp(x, p[-1])
#                   ^^ the number of layers has to be known when the model is compiled, but `layer` has only an upper bound
#                   help: give `Model` a number for `layer`


def some[tok, hidden, ffn, layer](x: {tok, hidden}, p: Stack[layer, Mlp[hidden, ffn]]):
    for q in p[:2]:
#            ^^^^^ the number of layers has to be known when the model is compiled, but `layer` has only an upper bound
#            help: give `Model` a number for `layer`
        x = step(x, q)
    return x


# fmt: on


def test_mistakes(mistakes):
    layer = {"sizes": SIZES | {"layer": UpTo(3)}}
    mistakes(
        {
            no_text: {"sizes": {"tok": "..10", "hidden": 4}},
            nothing: {"sizes": {"tok": UpTo(0), "hidden": 4}},
            apart: {"sizes": sizes_of(apart)},
            together: {"sizes": sizes_of(together)},
            end: {"sizes": sizes_of(end)},
            ahead: {"sizes": sizes_of(ahead)},
            loop: layer,
            count: layer,
            last: layer,
            some: layer,
        }
    )


def halves[tok, hidden](x: {tok, hidden}):
    return rotate_half(silu(x), axis=tok)


def test_what_only_the_compiler_finds():
    Model(halves, sizes_of(halves)).check()
    with pytest.raises(ModelError) as e:
        Placement(Model(halves, sizes_of(halves)), CHIPS).compile()
    assert "`tok:..10` can have an odd number of cells" in str(e.value)
    assert "return rotate_half(silu(x), axis=tok)" in str(e.value)


def test_help_is_in_the_words_of_python():
    e = fails("weights have one size in all runs", f=weights, sizes=sizes_of(weights))
    assert "give `Model` a number for `tok`" in str(e)
    assert "dim line" not in str(e)
    # at the line of the class that has the axis
    assert "gate: {hidden, ffn}" in str(e)
