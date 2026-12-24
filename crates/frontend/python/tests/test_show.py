"""The page that `System.show` writes. What is on it is tested by `moonlet-view`."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from models import mlp

from moonlet.model import System, build
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

ROOT = Path(__file__).parents[4]
SYSTEMS = ROOT / "crates/compiler/compile/tests/systems"
CORPUS = ROOT / "crates/moonlet/tests/corpus"

LONG = """topology
  level chip device
  level node = chip × 1  link

program
"""
LONG += "".join(f"  chip:ld{i}: load x{i} ← ext → x{i} : {{a:2}} f32 ^\n" for i in range(10001)) + "  return x1\n"


@pytest.fixture(scope="module")
def moonlet() -> Path:
    if not shutil.which("cargo"):
        pytest.skip("cargo is not installed")
    build = ["cargo", "build", "--locked", "-p", "moonlet-tools", "--bin", "moonlet", "--message-format", "json"]
    said = subprocess.run(build, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
    (file,) = [file for line in said.splitlines() if (file := json.loads(line).get("executable"))]
    return Path(file)


# one level; stages; layers on other devices, with sends; several memories; named programs
@pytest.mark.parametrize(
    "path",
    [SYSTEMS / "product-ffn", SYSTEMS / "stages", SYSTEMS / "layers-ffn", CORPUS / "memory/two-memories", CORPUS / "sections/prep-train"],
    ids=lambda p: p.name,
)
def test_the_same_page_as_the_command(path, moonlet, tmp_path):
    file = f"{path.name}.system.moonlet"
    subprocess.run([moonlet, "show", file, "--html", tmp_path / "command.html"], cwd=path.parent, stdout=subprocess.DEVNULL, check=True)
    System((path.parent / file).read_text(encoding="utf-8"), (), (), file).show(tmp_path / "python.html")
    assert (tmp_path / "python.html").read_bytes() == (tmp_path / "command.html").read_bytes()


def test_the_page_is_called_as_the_model(tmp_path):
    plan = compile(Placement(build(mlp, {"tok": 8, "hidden": 4, "ffn": 16}), Topology("chip", node=Level(2, "link")), {"chip": "ffn"}))
    plan.show(str(tmp_path / "a.html"))
    page = (tmp_path / "a.html").read_text(encoding="utf-8")
    assert re.findall("<title>(.*?)</title>", page) == ["mlp"]


@pytest.mark.parametrize("name", ["a", "a.htm", "a.html.txt", ".html"])
def test_a_page_ends_in_html(name, tmp_path):
    with pytest.raises(ValueError, match=re.escape(f"has to end in .html, or a browser shows its text: '{tmp_path / name}'")):
        System(LONG).show(tmp_path / name)
    assert not [*tmp_path.iterdir()]


def test_a_folder_that_is_not_there(tmp_path):
    text = (SYSTEMS / "product-ffn.system.moonlet").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no/a.html"):
        System(text).show(tmp_path / "no" / "a.html")


BROKEN = ROOT / "examples/matmul-2-chips-broken.system.moonlet"


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (LONG, "plan: the plan has 10001 lines"),
        (BROKEN.read_text(encoding="utf-8"), "plan: the verifier reports a violation: OP2 .* .line 8.: matmul"),
        ("no plan\n", "^plan:1:1: "),
    ],
    ids=["too long", "broken", "no plan"],
)
def test_no_page(text, says, tmp_path):
    with pytest.raises(ValueError, match=says):
        System(text).show(tmp_path / "a.html")
    assert not [*tmp_path.iterdir()]
