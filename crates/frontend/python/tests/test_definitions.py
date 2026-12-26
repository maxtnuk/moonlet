"""Operations that a model defines with `op`."""

import math
import re
from pathlib import Path

import numpy as np
import pytest
from helpers import fails, text_of

from moonlet import _native, ops
from moonlet.errors import no_operation
from moonlet.model import build
from moonlet.ops import Axis, NewAxis, op, silu, sort
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Tensor

try:
    import torch
except ModuleNotFoundError:
    torch = None

SIZES = {"tok": 8, "hidden": 4}


@op("x{*} -> {*}")
def gelu(x: Tensor):
    """A text is no code."""


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def top_k(x: Tensor, *, over: Axis, k: NewAxis): ...


@op("x{*, over}, at{over} n=number eps=decimal -> {*} whole over")
def pick(x: Tensor, at: Tensor, *, over: Axis, eps: float = 1e-6, n: int): ...


def best_of[tok, hidden, best](x: {tok, hidden}, k: int):
    v, i = top_k(gelu(x), over=hidden, k=(best, k))
    return sort(v, over=best)


def test_lines_and_calls():
    text = text_of(best_of, SIZES, warnings=["nothing reads i"], k=2)
    assert text.startswith("""dim tok:8, hidden:4

op gelu x{*} -> {*}
op sort x{*, over} -> {*, over} whole over
op top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

best_of(""")
    assert "  v, i = top_k(gelu(x), over=hidden, k=best:2)\n" in text


def picked[tok, hidden](x: {tok, hidden}, at: {hidden}):
    return pick(x, at, n=3, over=hidden) + pick(at=at, x=x, over=hidden, n=0, eps=0.5)


def test_values_in_order_and_numbers_by_name():
    """The order is that of the definition, and the usual number of the head is written too."""
    line = "return pick(x, at, over=hidden, n=3, eps=1e-6) + pick(x, at, over=hidden, n=0, eps=0.5)"
    assert line in text_of(picked, SIZES)


def test_for_two_chips():
    """The same line is in the system, and says that `hidden` has to be whole, so it is gathered."""
    m = build(best_of, SIZES, k=2)
    topology = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n"
    system = compile(Placement(m, topology, "place best_of on G:\n  chip: tok\n")).text
    assert "op top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over" in system
    (g,) = compile(Placement(m, topology, "place best_of on G:\n  chip: hidden\n")).gathers
    assert g.axes == ("hidden",)


@op("a{*}, b{*}, c{*} -> {*} linear (a, c), linear (b, c)")
def fused(a: Tensor, b: Tensor, c: Tensor): ...


def product_and_sum[tok, hidden](x: {tok, hidden}, y: {tok, hidden}):
    return fused(x, y, x)


def test_operands_that_can_be_partial_sums():
    assert "op fused a{*}, b{*}, c{*} -> {*} linear (a, c), linear (b, c)\n" in text_of(product_and_sum, SIZES)


def used[tok, hidden](x: {tok, hidden}, act):
    return act(x)


def test_as_a_setting():
    assert "return gelu(x)" in text_of(used, SIZES, act=gelu)
    assert "return silu(x)" in text_of(used, SIZES, act=silu)


def test_from_another_file(written):
    head = "from moonlet.ops import op\nfrom moonlet.weights import Tensor\n\n"
    written("their_ops", head + '@op("x{*} -> {*}")\ndef relu(x: Tensor): ...\n')
    _, m = written(
        "their_model", "from their_ops import relu\nimport their_ops\n\ndef f[a](x: {a}):\n    return relu(x) + their_ops.relu(x)\n"
    )
    assert "op relu x{*} -> {*}" in (text := text_of(m.f, {"a": 2}))
    assert "return relu(x) + relu(x)" in text


def test_nothing_is_run():
    with pytest.raises(TypeError, match="gelu is not computed by Python"):
        gelu(None)
    with pytest.raises(TypeError, match="op needs a definition"):
        op(best_of)
    with pytest.raises(TypeError, match="from a function, not from Operation"):
        op("x{*} -> {*}")(gelu)


def test_the_file_has_changed(written):
    head = "from moonlet.ops import op\n\ndef f[a](x: {a}):\n    return g(x)\n\n"
    path, m = written("changing", head + '@op("x{*} -> {*}")\ndef g(x): ...\n')
    path.write_text(head + '@op("x{a} -> {a}")\ndef g(x): ...\n', encoding="utf-8")
    fails("g was defined with another text: x{*} -> {*}", f=m.f, sizes={"a": 2})


# ---------------- mistakes ----------------
# fmt: off


@op("x{*, over}, at{over} n=number -> {*, over} whole over")
def short(x: Tensor, *, over: Axis, n: int): ...
#^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the head of short does not say the same as its definition
#help: write def short(x: Tensor, at: Tensor, *, over: Axis, n: int): ...


@op("x{*} -> {*, k}")
#   ^^^^^^^^^^^^^^^^ no operand has the axis k; a new axis needs 'k ≤ <axis of an operand>'
#   help: a definition is written like "x{*, over} -> {*, over} whole over"
def rule(x: Tensor, *, k: NewAxis): ...


@op("x{*} => {*}")
#         ^ expected the name of a number, found '=> {*}'
#         help: a definition is written like "x{*, over} -> {*, over} whole over"
def signs(x: Tensor): ...


@op("twice x{*} -> {*}")
#    ^^^^^ twice is the name already, so leave it out here
def twice(x: Tensor): ...


@op("x{*} -> {*}")
def softmax(x: Tensor): ...
#^^^^^^^^^^^^^^^^^^^^^^^^^^ softmax is always there, so no op line can define it
#help: choose another name


@op("x{*} -> {*}")
def body(x: Tensor):
    return x
#   ^^^^^^^^ nothing would run this: what body computes is up to the device program
#   help: for a formula, remove @op and write def body(x: {...}) -> {...}:
#   help: only if a device program of yours computes it, write ... here


@op("x{*, over}, at{over} eps=decimal -> {*, over} whole over")
def along(x: Tensor, at: Tensor, *, over: Axis, eps: float):
    return x * at + eps
#   ^^^^^^^^^^^^^^^^^^^ nothing would run this: what along computes is up to the device program
#   help: for a formula, remove @op, leave over= out of the calls, and write def along[rest, over](x: {rest, over}, at: {over}, *, eps: float) -> {rest, over}:
#   help: only if a device program of yours computes it, write ... here


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def with_new(x: Tensor, *, over: Axis, k: NewAxis):
    return x
#   ^^^^^^^^ nothing would run this: what with_new computes is up to the device program
#   help: for a formula, remove @op and write the axes of its inputs, as in def with_new[tok, hidden](x: {tok, hidden}):
#   help: only if a device program of yours computes it, write ... here


@op("x{*, over} -> {*} whole over")
def usual(x: Tensor, *, over: Axis = "hidden"): ...
#                       ^^^^^^^^^^ over is no number, so it can have no default


TEXT = "x{*} -> {*}"


@op(TEXT)
#   ^^^^ the definition of elsewhere has to be written here, in quotes
def elsewhere(x: Tensor): ...


def definitions[tok, hidden, best](x: {tok, hidden}):
    a = short(x, over=hidden, n=3)
    b = rule(x, k=(best, 2))
    c = signs(x)
    d = twice(x)
    e = softmax(x)
    g = body(x)
    h = usual(x)
    i = elsewhere(x)
    j = along(x, x, over=hidden, eps=1)
    l = with_new(x, over=hidden, k=(best, 2))
    return x


def calls[tok, hidden, best](x: {tok, hidden}, w: {hidden}):
    a, _ = top_k(x, over=hidden, k=2)
#                                  ^ k has to be a new axis and its size, not 2
#                                  help: write k=(best, 2)
    b, _ = top_k(x, over=hidden, k=(best, 0))
#                                         ^ a size has to be a number from 1, not 0
    c, _ = top_k(x, over=hidden, k=(best, 9))
#          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ top_k: the new axis best:9 must not be longer than hidden:4
#          help: x is {tok, hidden}
    d, _ = top_k(x, over=hidden, k=(tok, 8))
#                                   ^^^ the value has an axis tok already: {tok, hidden}
    e, _ = top_k(w, over=tok, k=(best, 2))
#                        ^^^ there is no axis tok in the value {hidden}
    g = gelu(x, over=hidden)
#               ^^^^^^^^^^^ gelu does not take over
#               help: it is called as gelu(x)
    h = pick(x, w, over=hidden, n=1.5)
#                                 ^^^ n has to be a whole number that is at least 0, not 1.5
    i = pick(x, x, over=hidden, n=1)
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ pick: the definition of pick allows no axis tok in at: {tok:8, hidden:4} f32
#       help: x is {tok, hidden}
#       help: at is {tok, hidden}
    j = pick(x, w, over=tok, n=1)
#                       ^^^ there is no axis tok in at {hidden}
    k, _ = ops.topk(x, over=hidden, k=2, to=best)
    return x


# fmt: on


def test_mistakes(mistakes):
    mistakes({definitions: {"sizes": SIZES}, calls: {"sizes": SIZES}})


def test_two_with_one_name():
    @op("x{*, over} -> {*} whole over")
    def gelu(x: Tensor, *, over: Axis): ...

    def both[tok, hidden](x: {tok, hidden}, other):
        return other(x, over=hidden) + mine(x)

    mine = globals()["gelu"]
    fails(
        "the model has two operations gelu: op gelu x{*, over} -> {*} whole over and op gelu x{*} -> {*}", f=both, sizes=SIZES, other=gelu
    )


def test_one_name_with_a_function():
    @op("x{*} -> {*}")
    def model(x: Tensor): ...

    mine = model

    def model[tok](x: {tok}):
        return mine(x)

    fails("model is also a function or a class of the model", f=model, sizes={"tok": 8})


# ---------------- operations that are not there ----------------


def no_body(x: Tensor, y: Tensor): ...


def no_body_with_keys(x: Tensor, *, over: Axis, n: int, eps: float = 1e-6):
    """A text is no body."""


def added[tok, hidden](x: {tok, hidden}):
    return no_body(x, x) + no_body(x, x)


def picked_of[tok, hidden](x: {tok, hidden}):
    return no_body_with_keys(x, over=tok, n=2)


@pytest.mark.parametrize(
    ("model", "head", "definition"),
    [
        (added, no_body, "x{*}, y{*} -> {*}"),
        (picked_of, no_body_with_keys, "x{*, over} n=number eps=decimal -> {*, over} whole over"),
    ],
)
def test_the_definition_for_a_head_without_a_body(model, head, definition):
    e = fails(f"{head.__name__} has no body, so it computes nothing", f=model, sizes=SIZES)
    assert len(e.problems) == 1, "said once, also if it is called twice"
    assert re.findall(r'@op\("(.*?)"\)', str(e)) == [definition]


@op("x{*}, y{*} -> {*}")
def two(x: Tensor, y: Tensor): ...


@op("x{*, over} n=number eps=decimal -> {*, over} whole over")
def keys(x: Tensor, *, over: Axis, n: int, eps: float = 1e-6): ...


def pasted[tok, hidden](x: {tok, hidden}):
    return two(x, x) + keys(x, over=tok, n=2)


def test_the_definitions_can_be_used():
    assert "two(x, x) + keys(x, over=tok, n=2, eps=1e-6)" in text_of(pasted, SIZES)


OWN = '@op("x{*} -> {*}") above def foo(x: Tensor): ...'
AS_FUNCTION = "with a formula of the operations that there are: def foo(x: {...}) -> {...}: return …"


def nowhere[tok](x: {tok}):
    return gelu_of_nowhere(x)  # ty: ignore[unresolved-reference]


def from_ops[tok](x: {tok}):
    return ops.erfc(x)  # ty: ignore[unresolved-attribute]


def from_ops_misspelled[tok](x: {tok}):
    return ops.softmx(x, over=tok)  # ty: ignore[unresolved-attribute]


def of_python[tok](x: {tok}):
    return math.sqrt(x)  # ty: ignore[invalid-argument-type]


def root_of_a_number[tok](x: {tok}, n: int = 3):
    return x * math.sqrt(4) + x / math.sqrt(n * 2)


def other_of_a_number[tok](x: {tok}):
    return x * math.exp(2)


def two_axes[tok, hidden](x: {tok, hidden}):
    return ops.sum(x, over=(tok, hidden))


@pytest.mark.parametrize(
    ("model", "says"),
    [
        (nowhere, ["there is no gelu_of_nowhere\n", *(s.replace("foo", "gelu_of_nowhere") for s in (AS_FUNCTION, OWN))]),
        (from_ops, ["moonlet.ops has no erfc\n", *(s.replace("foo", "erfc") for s in (AS_FUNCTION, OWN))]),
        (from_ops_misspelled, ["did you mean softmax?", OWN.replace("foo", "softmx")]),
        (of_python, ["math.sqrt cannot be called", "write sqrt(…), with sqrt from moonlet.ops"]),
        (root_of_a_number, ["math.sqrt cannot be called", "help: write 4 ** 0.5\n", "help: write (n * 2) ** 0.5"]),
        (other_of_a_number, ["math.exp cannot be called", "help: compute this number before build, and give it to the model as a setting"]),
        (two_axes, ["one axis is needed here, not 2", "is sum(sum(x, over=tok), over=hidden)"]),
    ],
)
def test_an_operation_that_is_not_there(model, says):
    fails(*says, f=model, sizes={k: v for k, v in SIZES.items() if k in {p.__name__ for p in model.__type_params__}})


def test_a_function_of_another_library_is_no_misspelling():
    """`silu` for `selu` would pass every check."""

    @op("x{*} -> {*}")
    def selw(x: Tensor): ...

    def model[tok](x: {tok}):
        return selw(selu(x)) + selx(x)  # ty: ignore[unresolved-reference]

    e = fails("there is no selu", "there is no selx", f=model, sizes={"tok": 8})
    assert [["did you mean selw?" in h for h in p.help] for p in e.problems] == [[False, False], [True, False, False]]


def test_no_function_is_recommended_in_itself():
    def bmn[tok](x: {tok}):
        return bnm(x)  # ty: ignore[unresolved-reference]

    (problem,) = fails("there is no bnm", f=bmn, sizes={"tok": 8}).problems
    assert not any("did you mean" in h for h in problem.help)


@pytest.mark.parametrize("name", ["erfc", "erfc_", "bmm", "lerp", "expit", "positive", "long", "short", "isin", "cosh_", "partition"])
def test_nothing_like_a_function_of_pytorch_is_recommended(name):
    assert not any("did you mean" in h for h in no_operation(name, ops.__all__))


@pytest.mark.parametrize(
    ("name", "changes", "result"),
    [
        ("matmul", {"over=…": "over=b"}, "{a}"),
        ("mean", {"over=…": "over=b"}, "{a}"),
        ("cat", {"(x, y), (a, b), to=c": "(x, y), (a, tok), to=c"}, "{c, b}"),
        ("view", {}, "{c}"),
    ],
)
def test_what_is_said_for_a_function_of_pytorch_can_be_written(name, changes, result, written):
    (help,) = no_operation(name, ops.__all__)
    formula = re.match(r"write (.*?)(?: with |, with | to make )", help)[1]
    for old, new in changes.items():
        assert old in formula
        formula = formula.replace(old, new)
    imports = re.findall(r"\b(sum|dot|join|flatten)(?=\()", formula)
    text = f"""
from moonlet.ops import {imports[0]}
def model[a, b, c, tok](x: {{a, b}}, y: {{tok, b}}, w: {{b}}, n: int) -> {result}:
    return {formula}
"""
    _, module = written(f"elsewhere_{name}", text)
    assert build(module.model, {"a": 2, "b": 3, "tok": 5}, n=3).check() is not None


def test_a_method_of_a_tensor_is_a_function_here():
    def model[tok, hidden](x: {tok, hidden}):
        return x.softmax(-1) + x.amax(-1) + x.silu() + x.T

    fails(
        "write softmax(x, over=…), with softmax from moonlet.ops",
        "write amax(x, over=…), with amax from moonlet.ops",
        "write silu(x), with silu from moonlet.ops",
        "leave it out: axes have names here",
        f=model,
        sizes={"tok": 8, "hidden": 4},
    )


def test_an_own_operation_with_an_axis(written):
    help = no_operation("mish", ops.__all__, over=True)[-1]
    definition, head = re.search(r"and (@op\(.*\)) above (def .*)", help).groups()
    text = f"""
from moonlet.ops import Axis, op
from moonlet.weights import Tensor
{definition}
{head}
def model[tok](x: {{tok}}):
    return mish(x, over=tok)
"""
    _, module = written("own_with_axis", text)
    assert "op mish x{*, over} -> {*, over} whole over" in build(module.model, {"tok": 8}).text


def test_a_call_with_an_axis_gets_an_operation_with_one():
    def model[tok](x: {tok}):
        return mish(x, over=tok)  # ty: ignore[unresolved-reference]

    fails(
        "there is no mish",
        '@op("x{*, over} -> {*, over} whole over") above def mish(x: Tensor, *, over: Axis): ...',
        f=model,
        sizes={"tok": 8},
    )


def test_importing_an_operation_that_is_not_there():
    with pytest.raises(ImportError) as e:
        exec("from moonlet.ops import softmx")
    assert str(e.value).startswith("moonlet.ops has no softmx\n  help: did you mean softmax?\n") and "@op(" in str(e.value)
    # whoever only asks gets the usual answer
    assert not hasattr(ops, "gelu") and getattr(ops, "gelu", None) is None


CELLS = [0.0, 1e-3, -1e-3, 0.3, -0.3, 1.0, -1.0, 2.5, -2.5, 9.0, -9.0, 30.0, -30.0, 100.0, -100.0, 1e4, -1e4, 1e15, -1e15]


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
@pytest.mark.parametrize("name", [n for n, *_ in _native.formulas()])
def test_the_formulas_are_the_functions_of_pytorch(written, name):
    """What the help says to write, pasted into a file as it is. A cell that is infinite divided by infinite would not be equal."""
    with pytest.raises(ImportError) as e:
        exec(f"from moonlet.ops import {name}")
    imports, head = re.search(r"write it as a function: (?:(.*?), and )?(def .*)", str(e.value)).groups()
    call = f"def f[n](x: {{n}}) -> {{n}}:\n    return {name}(x)\n"
    _, m = written(f"formula_{name}", "\n\n\n".join(filter(None, (imports, head, call))))
    x = np.concatenate([np.array(CELLS), np.random.default_rng(0).normal(size=200) * 4]).astype("float32")
    if name == "rsqrt":
        x = abs(x[1:]) + 1e-6
    plan = compile(Placement(build(m.f, {"n": len(x)}), Topology("chip").group("node", 1, "nvswitch"), {}))
    with plan.start() as devices:
        y = np.asarray(devices.run(x=x))
    theirs = getattr(torch, name, None) or getattr(torch.nn.functional, name)
    np.testing.assert_allclose(y, theirs(torch.tensor(x)).numpy(), rtol=1e-5, atol=1e-6)


def test_the_page_has_the_formulas():
    page = (Path(__file__).parents[4] / "docs/models/operations.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| `(\w+)\(x\)`.*? \| `(.*?)` \|$", page, re.MULTILINE) == [(n, formula) for n, formula, _ in _native.formulas()]


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
def test_gelu_says_which_one_it_is():
    """The two differ by up to 5e-4, which no check would notice."""

    def model[tok](x: {tok}):
        return ops.gelu(x)  # ty: ignore[unresolved-attribute]

    fails("this is the exact one, ", 'with approximate="tanh" has other values', f=model, sizes={"tok": 8})
    (only,) = (only for name, _, only in _native.formulas() if name == "gelu")
    x = torch.linspace(-6, 6, 1000)
    y = eval(only.split("other values: ")[1], {"exp": torch.exp, "x": x})
    assert abs(y - torch.nn.functional.gelu(x, approximate="tanh")).max() < 1e-6
    assert abs(y - torch.nn.functional.gelu(x)).max() > 1e-4


def of_torch[tok](x: {tok}):
    return torch.nn.functional.softmax(x, dim=0)


def own_of_torch[tok](x: {tok}):
    return torch.nn.functional.gelu(x)


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
@pytest.mark.parametrize(
    ("model", "help"),
    [
        (of_torch, "write softmax(…), with softmax from moonlet.ops"),
        (own_of_torch, "import erf, and def gelu(x: {...}) -> {...}: return x * "),
    ],
)
def test_functions_of_pytorch_are_no_model_functions(model, help):
    """The place is in the model, and not in a file of PyTorch."""
    e = fails("cannot be called in a model function", help, f=model, sizes={"tok": 4})
    assert [p.place.file for p in e.problems] == [__file__]


def test_a_size_of_an_axis_that_is_made():
    def model[tok, hidden, head, hd](x: {tok, hidden}):
        return ops.unflatten(x, hidden, to=(head, hd), sizes=(2, ...))

    fails("hd is in no input of model", "help: leave hd out of the sizes in build", f=model, sizes={"tok": 4, "hidden": 8, "hd": 4})
