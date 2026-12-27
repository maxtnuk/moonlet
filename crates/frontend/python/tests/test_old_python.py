"""What works before Python 3.14: recording PyTorch programs, and comparing them. The rest says that it needs a newer Python.

The modules for both begin with `from __future__ import annotations`, import only each other, and have no newer syntax.
"""

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import moonlet

ROOT = Path(__file__).parents[1]
FOLLOW = ROOT.parents[1] / "compiler/follow/tests"
SOURCE = ROOT / "src/moonlet"
LISTED = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["ruff"]["per-file-target-version"]
OLD = {file for pattern in LISTED for file in ROOT.glob(pattern) if file.is_relative_to(SOURCE)}
NEEDS = r"models need Python 3\.14 or newer, and this is 3\.1\d\.\d+\. Before 3\.14 there are `moonlet\.torch`, `Plan\.of`"


def module(file: Path, python: tuple[int, int] = (3, 12)) -> ast.Module:
    return ast.parse(file.read_text(encoding="utf-8"), feature_version=python)


def imports(body: list[ast.stmt], file: Path) -> set[Path]:
    """The files of this package that are imported, without those in an `if`."""
    found = set()
    for n in body:
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("moonlet.")):
            folder = file.parents[n.level - 1] if n.level else SOURCE.parent
            at = folder.joinpath(*(n.module or "").split("."))
            for to in [at] if n.module else [at / a.name for a in n.names]:
                found.add(to / "__init__.py" if to.is_dir() else to.with_suffix(".py"))
    return found


@pytest.mark.parametrize("file", sorted(OLD), ids=lambda f: str(f.relative_to(SOURCE)))
def test_a_module_for_an_old_python(file):
    tree = module(file)
    assert imports(tree.body, file) <= OLD | {SOURCE / "_native.py"}
    annotated = any(isinstance(n, ast.AnnAssign) or getattr(n, "annotation", None) or getattr(n, "returns", None) for n in ast.walk(tree))
    later = any(isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in tree.body)
    assert later or not annotated, "before 3.14, annotations are computed at once without `from __future__ import annotations`"


def test_the_other_modules():
    others = {*SOURCE.rglob("*.py")} - OLD
    assert not [f for f in others if "from __future__" in f.read_text(encoding="utf-8")]
    for name in moonlet.__all__:
        file = SOURCE / f"{name}.py"
        assert file in OLD or SOURCE / "_new_python.py" in imports(module(file, (3, 14)).body, file), f"{name} does not say what it needs"


def in_old_python(code: str, *args: object) -> str:
    """What this prints in 3.12 or 3.13. A newer Python only says that it is one, so that the messages are tested there too."""
    before = "import dataclasses, sys, typing; sys.version_info = min(sys.version_info[:3], (3, 13, 9))\n"
    r = subprocess.run([sys.executable, "-c", before + code, *map(str, args)], capture_output=True, encoding="utf-8", check=False)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("import moonlet.ops", "ImportError"),
        ("from moonlet.placement import Placement", "ImportError"),
        ("from moonlet import cost", "ImportError"),
        ("import moonlet; moonlet.layers", "AttributeError: moonlet.layers"),
        ("from moonlet.model import Model; Model(print, {})", "RuntimeError"),
    ],
)
def test_what_needs_a_new_one(code, error):
    said = in_old_python(f"try:\n  {code}\nexcept Exception as e: print(f'{{type(e).__name__}}: {{e}}')")
    assert re.match(f"{error}: {NEEDS}", said), said
    assert said.count("\n") == 1


def test_a_plan_is_compared_and_shown(tmp_path):
    """With a recording that another Python has written. Nobody gives the inputs, so `matches` has a condition."""

    def part(file: str, name: str) -> str:
        parts = (FOLLOW / file).read_text(encoding="utf-8").split("=== ")
        return next(text for head, _, text in (p.partition("\n") for p in parts) if head.split(" | ")[0] == name)

    (tmp_path / "plan.system.moonlet").write_text(part("systems.txt", "product"), encoding="utf-8")
    for name in ("right", "no reduce"):
        (tmp_path / name).mkdir()
        for k, lines in enumerate(part("runs.txt", f"product/{name}").split("moonlet recording 1\n")[1:]):
            (tmp_path / name / f"rank{k}.rec").write_text(f"moonlet recording 1\n{lines}", encoding="utf-8")
    code = """
import json
from pathlib import Path
from moonlet.model import Plan
from moonlet.view import show
folder = Path(sys.argv[1])
plan = Plan.of(folder / "plan.system.moonlet")
show(folder / "right", folder / "run.html")
plan.show(folder / "plan.html")
print(json.dumps([plan.follow(folder / name).kind for name in ("right", "no reduce")]))
"""
    assert json.loads(in_old_python(code, tmp_path)) == ["matches if", "different"]
    assert all("<html" in (tmp_path / page).read_text(encoding="utf-8") for page in ("run.html", "plan.html"))
