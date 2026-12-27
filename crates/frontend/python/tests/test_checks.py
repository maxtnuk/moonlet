"""`Plan.of`, `Plan.same`, `Plan.follow` and `moonlet.view`. What the comparisons find is tested in moonlet-same and moonlet-follow."""

import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest
from models import mlp as grouped

from moonlet._text.answer import Answer
from moonlet.errors import ModelError, Place, Problem
from moonlet.model import Model, Plan, build
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.view import show

EXAMPLES = Path(__file__).parents[4] / "examples"
LLAMA = EXAMPLES / "llama-mlp"
RUNS = [LLAMA / "run/right", LLAMA / "run/no-reduce", LLAMA / "run/first-half", EXAMPLES / "followed/right", EXAMPLES / "followed/twice"]
CHIPS = Topology("chip").group("node", 2, "nvswitch", bw=900)


def mlp[tok, hidden, ffn](x: {tok, hidden}, gate: {ffn, hidden}, up: {ffn, hidden}, down: {hidden, ffn}) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)


@pytest.fixture(scope="module")
def model() -> Model:
    return build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})


@pytest.fixture(scope="module")
def plan(model) -> Plan:
    return Placement(model, CHIPS, {"chip": "ffn"}).compile()


@pytest.fixture(scope="module")
def whole() -> dict[str, np.ndarray]:
    return {name: np.load(LLAMA / f"inputs/{name}.npy") for name in ("x", "gate", "up", "down")}


# the file of a plan


def by_hand(plan: Plan) -> str:
    return plan.text.replace("  return", "  # looked at\n  return")


@pytest.mark.parametrize(
    "change",
    [by_hand, lambda p: p.text.removesuffix("\n"), lambda _: "notes\n", lambda _: "\N{EURO SIGN}"],
    ids=["by hand", "cut", "no plan", "no newline"],
)
def test_save_keeps_a_file_with_something_else(change, plan, tmp_path):
    file = tmp_path / "a.system.moonlet"
    file.write_text(change(plan), encoding="utf-8", newline="")
    before = file.read_bytes()
    with pytest.raises(FileExistsError) as e:
        plan.save(file)
    message, help = str(e.value).split("\n  help: ")
    assert message.startswith(f"`{file}` is there already")
    assert f"`Plan.of(Path({str(file)!r}))`" in help
    assert traceback.extract_tb(e.value.__traceback__)[-1].filename == __file__
    assert file.read_bytes() == before
    plan.save(str(file), overwrite=True)
    assert file.read_bytes() == plan.text.encode()


@pytest.mark.parametrize("there", [b"", b"\r\n", None], ids=["empty", "other line ends", "nothing"])
def test_save_writes_where_nothing_is_lost(there, plan, tmp_path):
    file = tmp_path / "a.system.moonlet"
    if there is not None:
        file.write_bytes(there and plan.text.encode().replace(b"\n", there))
    plan.save(file)
    assert file.read_bytes() == plan.text.encode()


def test_save_again_does_not_write(plan, tmp_path):
    file = tmp_path / "a.system.moonlet"
    plan.save(file)
    os.utime(file, ns=(0, 0))
    plan.save(file)
    assert file.stat().st_mtime_ns == 0


def test_save_to_what_is_no_file(plan, tmp_path):
    with pytest.raises(OSError, match="directory|denied"):
        plan.save(tmp_path)
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        with subprocess.Popen(["cat", pipe], stdout=subprocess.PIPE) as reader:
            plan.save(pipe)
            assert reader.communicate(timeout=30)[0] == plan.text.encode()


# the answers


@pytest.mark.parametrize("inputs", [None, LLAMA / "inputs"], ids=["alone", "with inputs"])
@pytest.mark.parametrize("recording", RUNS, ids=lambda p: "/".join(p.parts[-2:]))
def test_the_same_answer_as_the_command(recording, inputs, plan, moonlet, tmp_path):
    if "followed" in recording.parts:
        plan, inputs = Plan.of(EXAMPLES / "matmul-2-chips.system.moonlet"), inputs and EXAMPLES / "matmul-2-chips.inputs"
    plan.save(tmp_path / "a.system.moonlet")
    more = ["--inputs", inputs] if inputs else []
    r = subprocess.run(
        [moonlet, "follow", tmp_path / "a.system.moonlet", recording, *more], capture_output=True, encoding="utf-8", check=False
    )
    answer = plan.follow(recording, inputs=inputs)
    assert (f"{answer}\n", bool(answer)) == (r.stdout.replace("--inputs", "inputs="), r.returncode == 0)


@pytest.mark.parametrize(
    ("recording", "given", "kind", "ranks"),
    [("right", True, "matches", []), ("right", False, "matches if", []), ("first-half", True, "different", [(1,)])],
)
def test_whole_inputs_in_memory(recording, given, kind, ranks, plan, whole):
    answer = plan.follow(LLAMA / "run" / recording, inputs=whole if given else None)
    assert (answer.kind, [p.ranks for p in answer.problems], bool(answer.conditions)) == (kind, ranks, not given)
    assert bool(answer) == (kind == "matches")


def test_where_a_run_is_different(plan):
    answer = plan.follow(str(LLAMA / "run/no-reduce"))
    (missing,) = answer.problems
    assert (missing.ranks, missing.place) == ((0, 1), Place("distributed.py", 19, 0, 0, ""))
    assert str(missing).startswith("rank 0 1, distributed.py:19: mlp.p is only this rank's part of a sum, and distributed.py:34 uses it")
    assert answer.help == (
        "add up what distributed.py:19 makes with an all_reduce over the ranks [0, 1], before distributed.py:34 uses it",
    )


def test_the_names_of_the_model(tmp_path):
    """`p.up` is `p_up` in the plan and in the recording."""
    weights = {name: np.random.default_rng(1).random(shape, "f4") for name, shape in {"x": (3, 2), "p.up": (2, 4)}.items()}

    def net[tok, hidden, ffn](x: {tok, hidden}, p: {hidden, ffn}) -> {tok, ffn}:
        return dot(x, p, over=hidden)

    plan = Placement(build(net, {"tok": 3, "hidden": 2, "ffn": 4}), CHIPS, {}).compile()
    assert plan.text.count("load p ") == 1
    named = Plan(plan.text.replace(" p ", " p_up ").replace(" p[", " p_up["), _names=(("p.up", "p_up"),))
    text = "moonlet recording 1\nrank {} of 2\ninput x %0:float32[3,2]&0\ninput p_up %1:float32[2,4]&1\n"
    text += "aten::mm(self=%0, mat2=%1) -> %2:float32[3,4]&2 @ f.py:1\nresult %2 @ f.py:2\nfinished\n"
    for rank in range(2):
        (tmp_path / f"rank{rank}.rec").write_text(text.format(rank), encoding="utf-8")
        for name, x in weights.items():
            np.save(tmp_path / f"rank{rank}.{name.replace('.', '_')}.npy", x)
    assert named.follow(tmp_path, inputs=weights).kind == "matches"
    with pytest.raises(TypeError, match=r"given twice: (p_up and p.up|p.up and p_up) are the same input"):
        named.follow(tmp_path, inputs={**weights, "p_up": weights["p.up"]})


@pytest.mark.parametrize(
    ("change", "error", "says"),
    [
        (lambda w: {"x": w["x"]}, ValueError, "the whole input gate was not given"),
        (lambda w: w | {"gat": w["gate"]}, ValueError, "the plan has no input gat. It has down, gate, up, x"),
        (lambda w: w | {"x": w["x"].T}, ValueError, "the whole input x has the shape [4, 6], and [6, 4] in the plan"),
        (lambda w: w | {"x": np.pad(w["x"], (0, 1))}, ValueError, "the whole input x has the shape [7, 5], and [6, 4] in the plan"),
        (lambda w: w | {"x": w["x"].astype("f8") + 1e-12}, ValueError, "the whole input x: "),
        (lambda w: w | {"x": "x.npy"}, TypeError, "x is a str, and not an array"),
        (lambda _: LLAMA / "run", FileNotFoundError, "run has no down.npy, gate.npy, up.npy, x.npy for the inputs of the plan"),
    ],
    ids=["too few", "another name", "turned", "padded", "not rounded", "no array", "no files"],
)
def test_inputs_that_are_wrong(change, error, says, plan, whole):
    with pytest.raises(error, match=re.escape(says)):
        plan.follow(LLAMA / "run/right", inputs=change(whole))


def test_a_folder_that_is_no_recording_of_now(plan, tmp_path):
    (tmp_path / "rank0.log").write_text("moonlet log 1\nrank 0 of 1\nfinished\n", encoding="utf-8")
    for call in (plan.follow, lambda folder: show(folder, tmp_path / "a.html")):
        with pytest.raises(ValueError, match=r"in an older format.*\n  help: record the program again"):
            call(tmp_path)
    (tmp_path / "of-moonlet-run/device0").mkdir(parents=True)
    (tmp_path / "of-moonlet-run/device0/recording.txt").touch()
    for call in (plan.follow, lambda folder: show(folder, tmp_path / "a.html")):
        with pytest.raises(
            ValueError, match=r"is a recording of moonlet run, and not of a PyTorch program\n  help: give it to moonlet run"
        ):
            call(tmp_path / "of-moonlet-run")


def test_no_recording(plan, tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing"):
        plan.follow(tmp_path / "nothing")
    with pytest.raises(ValueError, match=r"no file in .* ends in \.rec"):
        plan.follow(tmp_path)
    assert str(
        Placement(build(mlp, {"tok": 6, "hidden": 4, "ffn": 16}), Topology("chip").group("node", 4, "x"), {}).compile().follow(RUNS[0])
    ).startswith("unclear\n  the plan has 4 devices, and the recording is of 2 ranks\n")


NO_PROOF = Answer("looks equal", (), (Problem("a"),), ("b",), ("c",), "looks equal, for a few random inputs")


@pytest.mark.parametrize(
    ("answer", "true"),
    [
        (Answer("matches", notes=("a",)), True),
        (Answer("same"), True),
        (Answer("matches if", ("a",)), False),
        (NO_PROOF, False),
        (Answer("different"), False),
        (Answer("unclear"), False),
    ],
    ids=lambda x: x.kind if isinstance(x, Answer) else "",
)
def test_only_a_proof_is_true(answer, true):
    assert bool(answer) is true


def test_how_an_answer_is_written():
    assert str(NO_PROOF) == "looks equal, for a few random inputs\n  a\n  help: c\n  note: b"
    assert repr(NO_PROOF) == "<looks equal, for a few random inputs: a (and 2 more)>"
    assert repr(Answer("same")) == "<same>"


PROGRAMS = {
    "llama-mlp/check_run.py": ["right"],
    "llama-mlp/attention_plan.py": ["attention"],
    "decayed-sum/check_layer.py": [],
    **{f"pytorch-bugs/{bug}/plan.py": ["fixed"] for bug in ("bias", "group", "mean", "order")},
    # right too, but it is not proved
    "pytorch-bugs/litgpt/plan.py": [],
    "pytorch-bugs/litgpt/gemma/plan.py": [],
}


@pytest.mark.parametrize("program", PROGRAMS)
def test_the_examples_fail_unless_it_matches(program, tmp_path):
    """Who copies one of them into a script would not notice a mistake that is only printed."""
    folder = shutil.copytree((EXAMPLES / program).parent, tmp_path / "copy")
    runs = sorted((folder / "run").iterdir())
    done = {
        r.name: subprocess.run([sys.executable, Path(program).name, r], cwd=folder, capture_output=True, encoding="utf-8", check=False)
        for r in runs
    }
    assert [name for name, d in done.items() if d.returncode == 0] == PROGRAMS[program]
    assert all(d.returncode in (0, 1) and not d.stderr for d in done.values()), done


def test_what_pytest_shows(tmp_path):
    """The rank and the line of the source, without more than an `assert`."""
    (tmp_path / "test_it.py").write_text(
        f"""
from pathlib import Path
from moonlet.model import Plan
def test_it():
    plan = Plan.of(Path({str(EXAMPLES / "matmul-2-chips.system.moonlet")!r}))
    assert plan.follow({str(EXAMPLES / "followed/twice")!r})
""",
        encoding="utf-8",
    )
    run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp_path, tmp_path / "test_it.py"]
    said = subprocess.run(run, capture_output=True, encoding="utf-8", check=False).stdout
    assert re.search(r"assert <different: rank 0 1, matmul\.py:27: all_reduce of y, which every rank has whole", said), said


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
        (
            ("wide_dot : {tok:6, ffn:16/chip}", "wide_dot : {tok:6, ffn:16}"),
            "chip:m1",
            "chip:m1",
            "OP2: matmul of these inputs gives {tok:6, ffn:16/chip} f32, but the line says {tok:6, ffn:16} f32",
        ),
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


def test_a_broken_rule_says_what_to_write():
    text = """topology
  level chip device
  level node = chip × 4  nvswitch

program
  split chip = chip.a:2 × chip.b:2
  chip:ld1: load x ← ext → x : {t:8/chip.a} f64 ^chip.b
  nvswitch:ag1: all_gather x group=chip axis=t order=[0 1] → y : {t:8} f64 ^  after(chip:ld1)
  return y
"""
    with pytest.raises(ModelError) as e:
        Plan.of(text)
    (problem,) = e.value.problems
    assert problem.message.startswith("L12: ") and problem.help == ("write group=chip.a",)
    assert Plan.of(text.replace("group=chip ", "group=chip.a ")).text


@pytest.mark.parametrize(
    ("instruction", "says"),
    [
        ("sillu", ("did you mean silu?",)),
        ("mish", ("change the model in place of the plan, and compile it again", "write it as a function, with a formula")),
        (
            "sigmoid",
            ("change the model in place of the plan, and compile it again", "write it as a function: from moonlet.ops import exp, "),
        ),
        # no plan has it without an op line
        ("sorts", ("change the model in place of the plan, and compile it again",)),
    ],
)
def test_an_instruction_that_does_not_exist(instruction, says, plan):
    with pytest.raises(ModelError) as e:
        Plan.of(plan.text.replace(": silu ", f": {instruction} "))
    (problem,) = e.value.problems
    assert f"unknown instruction '{instruction}'" in problem.message
    assert all(h.startswith(s) for h, s in zip(problem.help, says))


@pytest.mark.parametrize("name", ["dot", "mm", "bmm", "einsum", "tensordot"])
def test_a_product_with_the_name_of_another_library(name, plan):
    with pytest.raises(ModelError) as e:
        Plan.of(plan.text.replace(": matmul ", f": {name} "))
    (help,) = e.value.problems[0].help
    (new,) = re.findall(rf"write (\w+) in place of {name}$", help)
    assert Plan.of(plan.text.replace(": matmul ", f": {new} ")).text == plan.text


def test_a_wrong_name_in_after_says_what_to_write(plan):
    line = next(x for x in plan.text.splitlines() if ": all_reduce" in x or ": all_gather" in x)
    name = line.split("after(")[1].rstrip(")")
    with pytest.raises(ModelError) as e:
        Plan.of(plan.text.replace(line, line.replace(f"after({name})", f"after({name}0)")))
    (problem,) = e.value.problems
    assert problem.message.endswith(f"waits for {name}0, which is no instruction of this program")
    assert problem.help == (f"write {name} in place of {name}0",)


# the same as a model


def test_the_same_as_the_model(plan, model):
    assert plan.same(model).kind == "same"
    # divided in another way
    assert Placement(model, CHIPS, {"chip": "hidden"}).compile().same(model)
    pieces = Placement(model, CHIPS, {"chip": ["tok", "mlp.tok"]}).compile().same(model)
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

    plan = Placement(build(left, {"t": 8}), CHIPS, {"chip": "t"}).compile()
    answer = plan.same(build(right, {"t": 8}))
    assert answer.kind == "unclear"
    assert answer.problems[0].help[-1] == "nothing proves that the result is another one: it can be computed in another way"


def test_same_needs_a_model(plan):
    with pytest.raises(TypeError, match=r"not a Plan\. Two plans compute the same if each is the same as one model"):
        plan.same(plan)
    with pytest.raises(ValueError, match=r"^plan:1:1: "):
        Plan("no plan\n").same(build(mlp, {"tok": 6, "hidden": 4, "ffn": 16}))
    broken = (EXAMPLES / "matmul-2-chips-broken.system.moonlet").read_text(encoding="utf-8")
    for f in (lambda p: p.same(build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})), lambda p: p.follow(RUNS[0])):
        with pytest.raises(ValueError, match="the plan has 2 violations, so its types say nothing"):
            f(Plan(broken))


# pages


def test_several_plans_on_the_page_of_the_command(moonlet, tmp_path):
    files = [EXAMPLES / "matmul-2-chips.system.moonlet", EXAMPLES / "matmul-2-chips-ffn.system.moonlet"]
    subprocess.run([moonlet, "show", *files, "--html", tmp_path / "command.html"], check=True, capture_output=True)
    show({str(f): Plan.of(f) for f in files}, tmp_path / "python.html")
    here, there = ((tmp_path / f"{name}.html").read_text(encoding="utf-8") for name in ("python", "command"))
    assert here.replace('"speeds_by":"hardware="', '"speeds_by":"--constants"') == there


def test_what_only_one_placement_has(tmp_path):
    model = build(grouped, {"tok": 8, "hidden": 4, "ffn": 16})
    plans = {axis: Placement(model, CHIPS, {"chip": axis}).compile() for axis in ("ffn", "hidden", "tok")}
    show(plans, tmp_path / "a.html")
    page = (tmp_path / "a.html").read_text(encoding="utf-8")
    assert "<title>ffn and hidden and tok</title>" in page
    assert all(f'"chip: {axis}"' in page for axis in plans)


@pytest.mark.parametrize("recording", RUNS, ids=lambda p: "/".join(p.parts[-2:]))
def test_the_page_of_a_run(recording, moonlet, tmp_path):
    subprocess.run([moonlet, "show", recording, "--html", tmp_path / "command.html"], check=True, capture_output=True)
    show(recording, tmp_path / "python.html")
    assert (tmp_path / "python.html").read_bytes() == (tmp_path / "command.html").read_bytes()


def test_no_page(plan, model, tmp_path):
    other = Placement(build(mlp, {"tok": 8, "hidden": 4, "ffn": 16}), CHIPS, {}).compile()
    to = tmp_path / "a.html"
    for what, more, error, says in [
        (plan, {}, TypeError, "For a single one, write plan.show(path)"),
        ([plan], {}, TypeError, "or the folder of a run, not a list"),
        ({}, {}, TypeError, "show needs names and plans"),
        ({"a": model}, {}, TypeError, "show needs names and plans"),
        (RUNS[0], {"hardware": Path("x")}, TypeError, "hardware= is for plans"),
        (tmp_path / "nothing", {}, FileNotFoundError, "nothing"),
        (tmp_path, {}, ValueError, "ends in .rec"),
    ]:
        with pytest.raises(error, match=re.escape(says)):
            show(what, to, **more)
    with pytest.raises(ValueError, match=r"^a and b are not plans of the same model: only a "):
        show({"a": plan, "b": other}, to)
    with pytest.raises(ValueError, match=re.escape("has to end in .html")):
        show(RUNS[0], tmp_path / "a.txt")
    assert not to.exists()


def test_traces_that_not_all_ranks_have(tmp_path):
    shutil.copytree(RUNS[0], tmp_path / "run")
    (tmp_path / "run/rank0.trace.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="every rank needs a trace"):
        show(tmp_path / "run", tmp_path / "a.html")


# folders without a recording


def an_empty_run(rank: int, ranks: int) -> str:
    return f"moonlet recording 1\nrank {rank} of {ranks}\nfinished\n"


@pytest.mark.parametrize(
    ("ranks", "says"),
    [
        ([(0, 2)], ("rank 1 of this run wrote no file here",)),
        ([(0, 2), (1, 2), (2, 4)], ("remove run/rank2.rec, from a run with another number of ranks",)),
        ([(0, 1)], ("compare them with a plan for 1 device, or run the program on 2 ranks, with a new folder for the recording",)),
        ([(0, 4)], ()),
    ],
    ids=["one is missing", "one of an older run", "another number of devices", "no sure advice"],
)
def test_logs_that_do_not_fit_the_plan(ranks, says, plan, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("run").mkdir()
    for rank, all in ranks:
        Path(f"run/rank{rank}.rec").write_text(an_empty_run(rank, all), encoding="utf-8")
    answer = plan.follow("run")
    assert answer.kind == "unclear" and "the plan has 2 devices" in answer.problems[0].message
    assert tuple(h.split(". ")[0] for h in answer.help) == says


def test_no_folder_with_the_whole_inputs(plan, tmp_path):
    with pytest.raises(
        FileNotFoundError, match=r"there is no folder .*nothing with \w+\.npy.*\n  help: save the whole inputs there, with np\.save, as "
    ):
        plan.follow(RUNS[0], inputs=tmp_path / "nothing")


def scaled[tok, hidden](x: {tok, hidden}, w: {hidden}) -> {tok, hidden}:
    return x * w


def test_the_help_about_a_folder_that_is_not_there_makes_one(tmp_path, monkeypatch):
    pytest.importorskip("torch", reason="PyTorch is not installed")
    monkeypatch.chdir(tmp_path)
    plan = Placement(build(scaled, {"tok": 2, "hidden": 3}), Topology("chip").group("node", 1, "link"), {}).compile()
    with pytest.raises(FileNotFoundError, match=r"^there is no folder run/new\n") as e:
        plan.follow("run/new")
    load, record = re.search(r"every rank: (from .*), and (with .*)", str(e.value)).groups()
    program = f"""
{load}
import torch
class Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))
    def forward(self, x):
        return x * self.w
model, x = Scaled(), torch.ones(2, 3)
{record}
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=100)
    assert plan.follow("run/new").kind == "matches if"
