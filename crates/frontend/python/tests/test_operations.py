"""The operations: which there are, how they are written, and what they need."""

import inspect
import types

import parts
import pytest
from helpers import text_of
from models import Mlp

from moonlet import _native, ops
from moonlet.ops import dot, put, rename, silu, softmax, top_k

# ---------------- which there are ----------------

# The functions in `ops` are for editors. The list that counts is the one in Rust.
GRAMMAR = {"dot", "rename", "take", "put"}


def test_same_names():
    assert {*ops.ALL.values()} - GRAMMAR == {name for name, *_ in _native.operations()}
    assert {f.__name__ for f in ops.ALL} == {
        n for n, f in vars(ops).items() if n[0] != "_" and isinstance(f, types.FunctionType) and f.__module__ == ops.__name__
    }


@pytest.mark.parametrize("name, axis, new_axis, results", _native.operations(), ids=lambda v: v if isinstance(v, str) else "")
def test_same_arguments_and_results(name, axis, new_axis, results):
    s = inspect.signature(getattr(ops, name))
    # Python has the size of a new axis and its name in two arguments
    want = ["x", *([axis] if axis else []), *([new_axis, "to"] if new_axis else [])]
    assert list(s.parameters) == want
    out = s.return_annotation
    assert (1 if out is ops.Tensor else len(out.__args__)) == results


def test_they_cannot_be_run():
    with pytest.raises(TypeError, match="dot is not computed by Python"):
        dot(1, 2, over=3)


# ---------------- how they are written ----------------


def cache[tok, ctx, h, t](q: {tok, h}, k: {tok, h}, kc: {ctx, h}, slot: {tok}):
    kc = put(kc, slot, k, over=ctx)
    s = dot(q, rename(kc, ctx, to=t, until=slot[tok]), over=h)
    return softmax(s, over=t), kc


def test_put_and_rename():
    t = text_of(cache, {"tok": 4, "ctx": 9, "h": 3})
    assert "kc = kc[ctx=slot <- k]" in t
    assert "rename(kc, ctx -> t where t <= slot[tok])" in t


def best_of[tok, hidden, best](x: {tok, hidden}, k: int) -> {tok}:
    v, i = top_k(x, over=hidden, k=k, to=best)
    return dot(v, softmax(v, over=best), over=best)


def test_top_k():
    assert "v, i = top_k(x, over=hidden, k=best:2)" in text_of(best_of, {"tok": 8, "hidden": 4}, warnings=["nothing reads i"], k=2)


def own_softmax[tok, hidden](x: {tok, hidden}):
    return softmax(parts.softmax(x), over=hidden)


def test_an_operation_keeps_its_name():
    t = text_of(own_softmax)
    assert "softmax_(x):\n  return softmax(x, over=hidden)" in t
    assert "return softmax(softmax_(x), over=hidden)" in t


# ---------------- mistakes ----------------
# fmt: off


def arguments[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    a = dot(x, p.gat, over=hidden)
#              ^^^^^ p has no weight gat. It has gate, up, down
#              help: did you mean gate?
    b = dot(x, p.gate, over=hiden)
#                           ^^^^^ there is no axis hiden in arguments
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


def formulas[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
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
#           help: it has gate, up, down
    g = -x
#       ^^ there is no subtraction yet
    return x


# fmt: on


def test_mistakes(mistakes):
    mistakes({arguments: {}, formulas: {}})
