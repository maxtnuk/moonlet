"""`Plan.of` and `Plan.same`. What the comparison finds is tested in moonlet-same."""

import re
from pathlib import Path

import pytest

from moonlet.errors import ModelError
from moonlet.model import Model, Plan, build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

EXAMPLES = Path(__file__).parents[4] / "examples"
CHIPS = Topology("chip").group("node", 2, "nvswitch", bw=900)


def mlp[tok, hidden, ffn](x: {tok, hidden}, gate: {ffn, hidden}, up: {ffn, hidden}, down: {hidden, ffn}) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)


@pytest.fixture(scope="module")
def model() -> Model:
    return build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})


@pytest.fixture(scope="module")
def plan(model) -> Plan:
    return compile(Placement(model, CHIPS, {"chip": "ffn"}))


# a plan that is a text


def test_a_plan_from_a_file(plan, tmp_path):
    plan.save(tmp_path / "a.system.moonlet")
    again = Plan.of(tmp_path / "a.system.moonlet")
    assert again.text == plan.text == Plan.of(plan.text).text
    with pytest.raises(TypeError, match=r"write Path\('a\.system\.moonlet'\)"):
        Plan.of("a.system.moonlet")


def test_only_a_file_has_to_end_with_a_newline(plan, tmp_path):
    lines = plan.text.splitlines()
    assert Plan.of("\n".join(lines)).text == plan.text
    (tmp_path / "cut.system.moonlet").write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ModelError, match="F1: the last line does not end with a newline"):
        Plan.of(tmp_path / "cut.system.moonlet")


@pytest.mark.parametrize(
    ("change", "line", "marked", "says"),
    [
        (("wide_dot : {tok:6, ffn:16/chip}", "wide_dot : {tok:6, ffn:16}"), "chip:m1", "chip:m1", "OP2: matmul: the output must be"),
        (("after(chip:ld1, chip:ld3)", "after(chip:ld1)"), "chip:m2", "chip:m2", "F8: "),
        (("matmul x", "matmul  x"), "chip:m1", " ", "F1: "),
        (("matmul x", "matmull x"), "chip:m1", None, ""),
    ],
    ids=["a type", "an order", "a space", "an instruction"],
)
def test_a_broken_rule(change, line, marked, says, plan):
    with pytest.raises(ModelError) as e:
        Plan.of(plan.text.replace(*change, 1))
    first = e.value.problems[0]
    assert first.place is not None
    assert (first.place.file, first.place.text.split(": ")[0].strip()) == ("<plan>", line)
    assert first.place.text == Plan(plan.text.replace(*change, 1)).text.splitlines()[first.place.line - 1]
    assert first.message.startswith(says)
    if marked == line:
        assert first.place.text[first.place.column - 1 : first.place.end - 1] == marked


# the same as a model


def test_the_same_as_the_model(plan, model):
    assert plan.same(model).kind == "same"
    # divided in another way
    assert compile(Placement(model, CHIPS, {"chip": "hidden"})).same(model)
    pieces = compile(Placement(model, CHIPS, {"chip": ["tok", "mlp.tok"]})).same(model)
    assert pieces and pieces.notes == (
        "the result mlp is in pieces, which together are the value of the model: {tok:6/chip, hidden:4} f32",
    )


def test_another_result(plan, model, tmp_path):
    """The place is in the model, and a note names the line of the plan."""
    text = plan.text.replace("hidden], up[", "hidden], gate[").replace("after(chip:ld1, chip:ld3)", "after(chip:ld1, chip:ld2)")
    (tmp_path / "changed.system.moonlet").write_text(text, encoding="utf-8")
    answer = Plan.of(tmp_path / "changed.system.moonlet").same(model)
    (problem,), (note,) = answer.problems, answer.notes
    # the marked line of the model is for `print`
    assert repr(answer).startswith("<different: ") and "\n" not in repr(answer)
    assert not answer and answer.kind == "different"
    assert problem.place is not None and problem.place.file == __file__
    assert problem.place.text[problem.place.column - 1 : problem.place.end - 1] == "dot(x, up, over=hidden)"
    assert "it reads gate here and up in the model" in problem.message
    number = next(n for n, line in enumerate(text.splitlines(), 1) if line.startswith("  chip:m2:"))
    assert re.fullmatch(rf"chip:m2 is in line {number} of .*changed\.system\.moonlet", note)


def test_computed_in_another_way():
    def left[t](x: {t}, y: {t}) -> {t}:
        return (x + y) + x * y

    def right[t](x: {t}, y: {t}) -> {t}:
        return x + (y + x * y)

    plan = compile(Placement(build(left, {"t": 8}), CHIPS, {"chip": "t"}))
    answer = plan.same(build(right, {"t": 8}))
    assert answer.kind == "unclear"
    assert answer.problems[0].help[-1] == "nothing proves that the result is another one: it can be computed in another way"


def test_same_needs_a_model(plan):
    with pytest.raises(TypeError, match=r"not a Plan\. Two plans compute the same if each is the same as one model"):
        plan.same(plan)
    with pytest.raises(ValueError, match=r"^plan:1:1: "):
        Plan("no plan\n").same(build(mlp, {"tok": 6, "hidden": 4, "ffn": 16}))
    broken = (EXAMPLES / "matmul-2-chips-broken.system.moonlet").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="the plan has 2 violations, so its types say nothing"):
        Plan(broken).same(build(mlp, {"tok": 6, "hidden": 4, "ffn": 16}))
