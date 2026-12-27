"""Mistakes that new users make, each in a folder of `problems`: the program with the mistake, what is said about it, and the program without it.

A new one is a new folder with `broken.py` and `fixed.py`. `pytest --write` writes `says.txt`: read it before a commit.
"""

import ast
import re
import runpy
from pathlib import Path

import pytest

from moonlet.errors import ModelError

PROBLEMS = sorted(p.parent for p in Path(__file__).parent.glob("problems/*/broken.py"))
each = pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.name)


def test_there_are_problems():
    assert len(PROBLEMS) >= 5


@each
def test_what_is_said(problem, capsys, request, monkeypatch):
    monkeypatch.chdir(problem)
    try:
        runpy.run_path("broken.py")
        said = capsys.readouterr().out
    except (ModelError, ValueError, TypeError, OSError) as e:
        said = f"{str(e).strip()}\n"
    # what is wrong, and how to repair it
    assert said.strip() and "\n  help: " in said
    file = problem / "says.txt"
    if request.config.getoption("--write"):
        file.write_text(said, encoding="utf-8")
    assert said == file.read_text(encoding="utf-8")


# the answers of `follow` do not have them yet
WITH_BACKTICKS = [p for p in PROBLEMS if ".follow(" not in (p / "broken.py").read_text(encoding="utf-8")]


@pytest.mark.parametrize("problem", WITH_BACKTICKS, ids=lambda p: p.name)
def test_code_in_a_sentence_has_backticks(problem):
    program = ast.parse((problem / "broken.py").read_text(encoding="utf-8"))
    axes = {n.name for n in ast.walk(program) if isinstance(n, (ast.TypeVar, ast.TypeVarTuple))} - {"out"}  # as in "leave it out"
    # not the lines of code, of shapes, of marks and of calls
    other = r"  \||in |  [\w.]+ +[{\[]| +\^"
    sentences = [line for line in (problem / "says.txt").read_text(encoding="utf-8").splitlines() if not re.match(other, line)]
    outside = re.sub("`[^`]*`", "", "\n".join(sentences))
    assert not axes & set(re.findall(r"\w+", outside)) and not re.search("[«»{}`]", outside), outside


@each
def test_the_repaired_program(problem, monkeypatch):
    monkeypatch.chdir(problem)
    made = runpy.run_path("fixed.py")
    assert made["plan"].warnings == ()
    # of a PyTorch program, whose recording is in the folder
    assert made.get("answer", True)


PASTED = [
    "axes-in-one-string",
    "devices-with-only-padding",
    "fewer-entries-than-devices",
    "folder-of-the-recording",
    "helper-axis",
    "level-and-axis-turned",
    "level-of-all-devices",
    "levels-in-the-value",
    "tokens-over-two-machines",
]


@pytest.mark.parametrize("name", PASTED)
def test_the_help_can_be_pasted(name):
    broken, fixed, says = (
        (PROBLEMS[0].parent / name / f).read_text(encoding="utf-8").splitlines() for f in ("broken.py", "fixed.py", "says.txt")
    )
    (new,) = (line for line in fixed if line not in broken)
    helps = [line for line in says if line.startswith("  help: ")]
    # a name alone is no code to paste
    shown = [c or path for line in helps for c, path in re.findall(r'`([^`]+)`|(?<= in )("[^"]+")$', line) if not c.isidentifier()]
    assert any(s in new for s in shown)


def test_a_function_in_the_help_can_be_pasted():
    folder = PROBLEMS[0].parent / "operation-in-a-plan"
    (line,) = re.findall(r"^def gelu.*(?=  # fmt)", (folder / "fixed.py").read_text(encoding="utf-8"), re.MULTILINE)
    assert f", and `{line}`\n" in (folder / "says.txt").read_text(encoding="utf-8")
