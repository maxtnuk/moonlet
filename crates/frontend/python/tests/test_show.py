"""The page that `System.show` writes. What is on it is tested by `moonlet-view`."""

import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from models import mlp

from moonlet._measure import Speeds
from moonlet.cost import Hardware, estimate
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
PLANS = {
    p.name: p.with_name(f"{p.name}.system.moonlet")
    for p in (
        SYSTEMS / "product-ffn",
        SYSTEMS / "stages",
        SYSTEMS / "layers-ffn",
        CORPUS / "memory/two-memories",
        CORPUS / "sections/prep-train",
    )
}
WITHOUT_TIMES = ("two-memories", "prep-train")


@pytest.mark.parametrize("name", PLANS)
def test_the_same_page_as_the_command(name, moonlet, tmp_path):
    file = PLANS[name]
    plan = System(file.read_text(encoding="utf-8"), (), (), file.name)
    links = re.findall(r"(\w+) bw=", plan.text)
    gpu = Hardware(1e14, 2e12, latency=dict.fromkeys(links, 1e-6), bytes_per_s={"silu": 5e11}, start=1e-6)
    gpu.save(tmp_path / "my.constants")

    def command(*speeds) -> str:
        run = [moonlet, "show", file.name, "--html", tmp_path / "command.html", *speeds]
        r = subprocess.run(run, cwd=file.parent, capture_output=True, encoding="utf-8", check=False)
        if r.returncode:
            raise ValueError(r.stderr.strip())
        return (tmp_path / "command.html").read_text(encoding="utf-8")

    def python(**speeds) -> str:
        plan.show(tmp_path / "python.html", **speeds)
        return (tmp_path / "python.html").read_text(encoding="utf-8").replace('"speeds_by":"hardware="', '"speeds_by":"--constants"')

    assert python() == command()
    if name in WITHOUT_TIMES:
        assert '"speeds_by"' not in python()
        with pytest.raises(ValueError) as here:
            python(hardware=gpu)
        with pytest.raises(ValueError) as there:
            command("--constants", tmp_path / "my.constants")
        said = str(there.value).splitlines()[0].replace("--constants", "hardware=")
        assert str(here.value) in said and "only" in said
        return
    timed = command("--constants", tmp_path / "my.constants")
    assert python(hardware=tmp_path / "my.constants") == timed != command()
    # only where they are from is another text
    assert python(hardware=gpu).replace('"speeds":"given in Python"', f'"speeds":"in {tmp_path / "my.constants"}"') == timed


def test_the_page_is_called_as_the_model(tmp_path):
    plan = compile(Placement(build(mlp, {"tok": 8, "hidden": 4, "ffn": 16}), Topology("chip", node=Level(2, "link")), {"chip": "ffn"}))
    plan.show(str(tmp_path / "a.html"))
    page = (tmp_path / "a.html").read_text(encoding="utf-8")
    assert re.findall("<title>(.*?)</title>", page) == ["mlp"]


SPEEDS = Speeds(1e14, 2e12, {"silu": 5e11}, 1e-6, "Made 1, f32, measured with nothing on 2026-12-25\nmatmul of 4 x 4")
MEASURED = Hardware(1e14, 2e12, {}, {"silu": 5e11}, 1e-6, SPEEDS)
LINK = {"latency": {"link": 1e-6}}


def shown(tmp_path, bw: float | None = 900, **options) -> tuple[dict, System]:
    """What the page gets, and the plan."""
    plan = compile(
        Placement(build(mlp, {"tok": 8, "hidden": 4, "ffn": 16}), Topology("chip", node=Level(2, "link", bw=bw)), {"chip": "ffn"})
    )
    plan.show(tmp_path / "a.html", **options)
    text = (tmp_path / "a.html").read_text(encoding="utf-8")
    return json.loads(text.split('type="application/json">')[1].split("</script>")[0])[0], plan


@pytest.mark.parametrize(
    ("hardware", "says"),
    [
        (replace(MEASURED, **LINK), "of Made 1, f32, measured with nothing on 2026-12-25, except for those of the links"),
        (replace(MEASURED, muls_per_s=1.0, **LINK), "given in Python"),
        (Hardware(1, 1, **LINK), "given in Python"),
    ],
    ids=["measured", "changed", "made up"],
)
def test_where_the_speeds_are_from(hardware, says, tmp_path):
    page, plan = shown(tmp_path, hardware=hardware)
    order, overlapped, one_by_one = page["clocks"]
    assert (order["speeds"], overlapped["speeds"], one_by_one["speeds"]) == (None, says, says)
    e = estimate(plan, hardware, loaded=True)
    ends = [max(end for spans in c["spans"] for _, end, _ in spans) for c in (one_by_one, overlapped)]
    assert ends == pytest.approx([e.seconds, e.overlapped])


@pytest.mark.parametrize(
    ("bw", "hardware", "says"),
    [
        (None, replace(MEASURED, **LINK), r"mlp: link:ar1 has no time: bandwidth of link is unknown"),
        (900, MEASURED, r"mlp: link:ar1 has no time: the constants have no latency\.link"),
    ],
    ids=["no bandwidth", "no latency"],
)
def test_a_line_without_a_time(bw, hardware, says, tmp_path):
    with pytest.raises(ValueError, match=says):
        shown(tmp_path, bw=bw, hardware=hardware)
    assert not [*tmp_path.iterdir()]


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
