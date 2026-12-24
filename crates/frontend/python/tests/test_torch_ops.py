"""`ops=` of `moonlet.torch`: what the log says of functions that stand for one instruction. The crate moonlet-follow has the tests of what follows."""

import functools
import sys

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is not installed")

from moonlet import torch as log


def rule(q, k, /, *more, g=None, n=64, **rest):
    return q * k, None


def outer(q):
    return rule(q, rule(q, q)[0])[0]


class Rule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))

    def forward(self, q, *, how="sum"):
        if how == "fails":
            raise ValueError(how)
        return {"out": q + self.w}

    def twice(self, q):
        return q * 2


def product(n):
    def scaled(q):
        return q * n

    return scaled


@functools.wraps(rule)
def wrapped(*args, **kwargs):
    return rule(*args, **kwargs)


def calls(tmp_path, ops, run):
    """The lines about functions, without the places of the calls."""
    with log.Log(tmp_path, ops=ops):
        run()
    lines = (tmp_path / "rank0.log").read_text().splitlines()
    return [line.split(" @ ")[0] for line in lines if line.startswith(("call ", "called "))]


T = "%0:float32[3]&0"
X = torch.ones(3)


@pytest.mark.parametrize(
    ("f", "run", "said"),
    [
        (rule, lambda: rule(X, X, g=X), [f"q={T}, k=%0, g=%0, n=64"]),
        (rule, lambda: rule(X, X, 1, 2, n=3, eps=0.5), [f"q={T}, k=%0, n=3, more.0=1, more.1=2, eps=0.5"]),
        # one stands in a wrapper, and the function inside is called
        (wrapped, lambda: wrapped(X, X), [f"q={T}, k=%0, n=64"]),
        # the inner calls are the inside of the outer one
        ({"rule": rule, "all": outer}, lambda: (outer(X), rule(X, X)), [f"q={T}", "q=%0, k=%0, n=64"]),
    ],
    ids=["by name", "more arguments", "a wrapper", "one within another"],
)
def test_the_arguments_of_a_function(tmp_path, f, run, said):
    got = calls(tmp_path, f if isinstance(f, dict) else {"rule": f}, run)
    assert [line.split("(", 1)[1][:-1] for line in got[::2]] == said
    assert [line.split()[0] for line in got] == ["call", "called"] * len(said)


def test_a_call(tmp_path):
    with log.Log(tmp_path, ops={"rule": (rule, "tok * head, 1")}) as out:
        here = sys._getframe().f_lineno + 1
        y, _ = rule(X, X)
        out.result(y)
    first = rule.__code__.co_firstlineno
    assert (tmp_path / "rank0.log").read_text().splitlines()[3:] == [
        f"op rule rule test_torch_ops.py:{first} [tok·head, 1]",
        f"call 0 op::rule(q={T}, k=%0, n=64) @ test_torch_ops.py:{here}",
        f"aten::mul(self=%0, other=%0) -> %1:float32[3]&1 @ test_torch_ops.py:{first + 1}",
        "called 0 -> [%1, none]",
        f"result %1 @ test_torch_ops.py:{here + 1}",
        "finished",
    ]


def test_a_module(tmp_path):
    one, other = Rule(), Rule()

    def run():
        one(X)
        other(X)
        with pytest.raises(ValueError, match="fails"):
            one(X, how="fails")
        one(X)

    got = calls(tmp_path, {"rule": one}, run)
    assert [line.split("(")[0] for line in got[::2]] == ["call 0 op::rule", "call 1 op::rule", "call 2 op::rule"]
    assert got[0] == f"call 0 op::rule(q={T}, how='sum')"
    assert (got[1], got[3]) == ("called 0 -> [%2]", "called 1 raised")
    assert got[5].startswith("called 2 -> [")
    assert not one._forward_hooks
    assert not one._forward_pre_hooks


def test_only_this_function(tmp_path):
    """Of a method only the one of this object, and of two functions with the same code only the one that was given."""
    one, other, by_two, by_three = Rule(), Rule(), product(2), product(3)
    run = [lambda: other.twice(X), lambda: one.twice(X), lambda: by_three(X), lambda: by_two(X)]
    got = calls(tmp_path, {"twice": one.twice, "double": by_two}, lambda: [f() for f in run])
    assert [line.split(")")[0] for line in got[::2]] == ["call 0 op::twice(q=%0", "call 1 op::double(q=%0"]


def test_an_error(tmp_path):
    def fails(q):
        return rule(q)

    def run():
        with pytest.raises(TypeError):
            fails(X)
        rule(X, X)

    got = calls(tmp_path, {"fails": fails}, run)
    assert got == [f"call 0 op::fails(q={T})", "called 0 raised"]


def test_nothing_is_watched_afterwards(tmp_path):
    tools = [sys.monitoring.get_tool(k) for k in range(6)]
    with pytest.raises(ValueError, match="stop"), log.Log(tmp_path, ops={"rule": rule, "module": Rule()}):
        raise ValueError("stop")
    assert [sys.monitoring.get_tool(k) for k in range(6)] == tools
    # and the next log can be opened
    assert len(calls(tmp_path / "b", {"rule": rule}, lambda: rule(X, X))) == 2


def bits(q):
    yield q


@pytest.mark.parametrize(
    ("ops", "error", "said"),
    [
        ({"rule": torch.exp}, TypeError, "only functions that are written in Python and modules can be watched"),
        ({"rule": bits}, TypeError, "bits gives its results bit by bit"),
        ({"rule": (rule, 3)}, TypeError, "a function with the axes of its results"),
        ({"rule": (rule, "")}, ValueError, "'' is not the axes of a result"),
        ({"a rule": rule}, ValueError, "'a rule' is not the name of an instruction, as in the line `op a_rule …`"),
        ({"rule": rule, "again": rule}, ValueError, "rule and again are both rule"),
    ],
    ids=["built in", "a generator", "a number", "no axes", "a name", "twice"],
)
def test_what_is_refused(tmp_path, ops, error, said):
    with pytest.raises(error, match=said):
        log.Log(tmp_path, ops=ops)
