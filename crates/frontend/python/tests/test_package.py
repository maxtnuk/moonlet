"""The package itself: its pages in the documents, and which part imports which."""

import ast
import re
import subprocess
import sys
import types
from pathlib import Path

import moonlet

ROOT = Path(__file__).parents[1]


def test_pages(tmp_path):
    docs = ROOT.parents[2] / "docs"
    blocks = {p: re.findall(r"```(\w+)\n(.*?)```", p.read_text(encoding="utf-8"), re.DOTALL) for p in sorted(docs.rglob("*.md"))}
    for name in ["mlp", "mistakes", "own_operation", "decode", "placements", "fastest", "times", "pieces"]:
        code = (ROOT / "examples" / f"{name}.py").read_text(encoding="utf-8")
        assert any(("python", code) in all for all in blocks.values()), name
    # a test of moonlet-tools runs all that the pages show, but not when only the package changes
    path = r"python (crates/frontend/python/examples/\S+)"
    one = re.compile(rf"^(?:<!-- run: {path} -->\n```console\S*\n|```console\S*\n\$ {path}\n)(.*?)^```", re.DOTALL | re.MULTILINE)
    shown = [m.groups() for p in docs.rglob("*.md") for m in one.finditer(p.read_text(encoding="utf-8")) if "\n$ " not in m[3]]
    assert len(shown) > 4
    # not in the repository itself: some of them write a page
    for name in ("crates", "examples"):
        (tmp_path / name).symlink_to(ROOT.parents[2] / name)
    for hidden, typed, out in shown:
        r = subprocess.run([sys.executable, hidden or typed], cwd=tmp_path, capture_output=True, encoding="utf-8", check=True)
        assert r.stdout == out


def test_the_model_of_the_readme(tmp_path):
    code, text = re.findall(r"```(?:python|text)\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    (tmp_path / "layer.py").write_text(code, encoding="utf-8")
    r = subprocess.run([sys.executable, "layer.py"], cwd=tmp_path, capture_output=True, encoding="utf-8", check=True)
    assert r.stdout == text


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
    "_new_python",
    "_given",
    "topology",
    "_recorded_names",
    "running",
    "_names",
    "dtypes",
    "_tensor",
    "weights",
    "ops",
    "layers",
    "_source",
    "_measure",
    "_measure_torch",
    "_link_torch",
    "_link",
    "_hardware",
    "_text",
    "placement",
    "cost",
    "view",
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
