"""The package itself: its pages in the documents, and which part imports which."""

import ast
import re
import subprocess
import sys
import types
from pathlib import Path

import moonlet

ROOT = Path(__file__).parents[1]


def test_pages():
    docs = ROOT.parents[2] / "docs"
    text = "".join(p.read_text(encoding="utf-8") for p in [docs / "python.md", *sorted((docs / "python").glob("*.md"))])
    blocks = re.findall(r"```(\w+)\n(.*?)```", text, re.DOTALL)
    for name in ["mlp", "two_chips", "mistakes", "own_operation", "decode", "placements", "fastest", "times", "pieces"]:
        code = (ROOT / "examples" / f"{name}.py").read_text(encoding="utf-8")
        assert ("python", code) in blocks
    shown = [b for kind, b in blocks if kind == "console" and b.startswith("$ python ")]
    assert len(shown) == 7
    for b in shown:
        command, out = b.split("\n", 1)
        r = subprocess.run([sys.executable, *command.split()[2:]], cwd=ROOT.parents[2], capture_output=True, encoding="utf-8", check=True)
        assert r.stdout == out


def test_the_package_shows_only_modules():
    # `moonlet.torch` is there only after somebody imported it
    assert {n for n in vars(moonlet) if n[0] != "_"} - {"torch"} == {*moonlet.__all__}
    for name in moonlet.__all__:
        module = getattr(moonlet, name)
        assert isinstance(module, types.ModuleType)
        assert all(hasattr(module, n) for n in module.__all__)


# From below to above. Each may import what stands before it.
PARTS = [
    "_native",
    "errors",
    "_given",
    "topology",
    "_log_names",
    "running",
    "dtypes",
    "weights",
    "ops",
    "layers",
    "_source",
    "_measure",
    "_measure_torch",
    "_hardware",
    "_text",
    "placement",
    "cost",
    "_eval",
    "model",
    "__init__",
    "torch",
]


def test_parts_import_only_what_is_below():
    level = {name: i for i, names in enumerate(PARTS) for name in names.split(", ")}
    root = Path(moonlet.__file__).parent
    found = set()
    for file in root.rglob("*.py"):
        path = file.relative_to(root).with_suffix("").parts
        found.add(path[0])
        for n in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            # the lints find all other dynamic imports
            assert not isinstance(n, ast.Name) or n.id != "__import__"
            if not isinstance(n, ast.ImportFrom) or n.level != len(path):
                continue
            for to in [n.module.split(".")[0]] if n.module else [a.name for a in n.names]:
                assert level[to] <= level[path[0]], f"{'/'.join(path)} imports {to}"
                assert to != path[0], f"{'/'.join(path)} imports its own part from outside"
    assert found == {*level} - {"_native"}
