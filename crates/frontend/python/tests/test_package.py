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


def test_links_of_the_readme_work_outside_the_repository():
    top = ROOT.parents[2]
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    links = re.findall(r"\]\(([^)#]+)", text)
    # it is also the page of the package, where a path in the repository leads nowhere
    assert links and all(link.startswith("https://") for link in links)
    for page in re.findall(r"https://maxtnuk\.github\.io/moonlet/([^)#]+)\.html", text):
        assert (top / "docs" / f"{page}.md").is_file(), page
    for path in re.findall(r"https://github\.com/maxtnuk/moonlet/blob/main/([^)#]+)", text):
        assert (top / path).is_file(), path


def test_the_package_shows_only_modules():
    # `moonlet.torch` is there only after somebody imported it
    assert {n for n in vars(moonlet) if n[0] != "_"} - {"torch"} == {*moonlet.__all__}
    for name in moonlet.__all__:
        module = getattr(moonlet, name)
        assert isinstance(module, types.ModuleType)
        assert all(hasattr(module, n) for n in module.__all__)


def test_a_module_for_users_defines_only_what_they_use():
    root = Path(moonlet.__file__).parent
    files = [f for f in root.rglob("*.py") if not any(p.startswith("_") and p != "__init__.py" for p in f.relative_to(root).parts)]
    assert {f.relative_to(root).as_posix() for f in files} == {"__init__.py", "torch/__init__.py", *(f"{n}.py" for n in moonlet.__all__)}
    for file in files:
        body = ast.parse(file.read_text(encoding="utf-8")).body
        shown = next(ast.literal_eval(s.value) for s in body if isinstance(s, ast.Assign) and s.targets[0].id == "__all__")
        assert {n for n in defined(body) if not n.startswith("_")} <= {*shown}, file.name


def defined(body):
    """The names that these lines define, without those that they import."""
    for s in body:
        match s:
            case ast.FunctionDef(name=name) | ast.ClassDef(name=name) | ast.TypeAlias(name=ast.Name(id=name)):
                yield name
            case ast.If() | ast.For():
                yield from defined([*s.body, *s.orelse])
            case ast.Assign() | ast.AnnAssign():
                targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                yield from (n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))


# From below to above. Each may import what stands before it.
PARTS = [
    "_native",
    "_words",
    "errors",
    "_new_python",
    "_instead",
    "_given",
    "_at_call",
    "_from_python",
    "_save",
    "_joined",
    "topology",
    "_recorded_names",
    "_values",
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
    "_eval",
    "_plan",
    "placement",
    "cost",
    "view",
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
