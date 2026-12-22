"""Compiling for several devices: the files of `moonlet compile`, and mistakes in all three texts."""

import pickle
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import two_chips
from helpers import SIZES
from models import Net, mlp, step

from moonlet import _native
from moonlet.errors import ModelError
from moonlet.model import Model, System, build
from moonlet.ops import dot, silu, softmax

ROOT = Path(__file__).parents[1]
CRATE = ROOT.parents[1] / "compiler" / "compile"
SYSTEMS = CRATE / "tests" / "systems"
CHIPS = CRATE / "tests" / "topology" / "chips-2.topo.moonlet"


def product[tok, hidden, ffn](x: {tok, hidden}, W: {hidden, ffn}):
    y = dot(x, W, over=hidden)
    return y


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    return x


def model_of(f) -> Model:
    return build(f, {str(a): SIZES[str(a)] for a in f.__type_params__})


def used(placement: Path, kind: str) -> Path:
    """The file in one of the `use` lines."""
    (name,) = re.findall(rf"^use (\S+\.{kind}\.moonlet)", placement.read_text(encoding="utf-8"), re.MULTILINE)
    return placement.parent / name


# ---------------- the same files ----------------

# The tests of the compiler compare these files with what it makes.
ALL = sorted(p.name.split(".")[0] for p in SYSTEMS.glob("*.system.moonlet"))


@pytest.mark.parametrize("name", ALL)
def test_the_systems_of_the_compiler(name):
    place = SYSTEMS / f"{name}.place.moonlet"
    texts = [p.read_text(encoding="utf-8") for p in (used(place, "logical"), used(place, "topo"), place)]
    text, *problems = _native.compile(*texts)
    assert all(p.warning for found in problems for p in found)
    assert text == (SYSTEMS / f"{name}.system.moonlet").read_text(encoding="utf-8")


# one level; two levels and padding; stages
@pytest.mark.parametrize("name", ["product-ffn", "padded", "stages"])
def test_the_same_from_python(name, tmp_path):
    place = SYSTEMS / f"{name}.place.moonlet"
    topology = used(place, "topo")
    system = model_of(product).compile(topology, place)
    system.save(tmp_path / "a.system.moonlet")
    assert (tmp_path / "a.system.moonlet").read_bytes() == (SYSTEMS / f"{name}.system.moonlet").read_bytes()
    texts = model_of(product).compile(topology.read_text(encoding="utf-8"), place.read_text(encoding="utf-8"))
    assert texts.text == system.text
    assert pickle.loads(pickle.dumps(system)) == system


def test_without_a_placement_nothing_is_divided():
    whole = model_of(net).compile(CHIPS)
    assert whole == model_of(net).compile(CHIPS, "place net on G:\n")
    assert "/chip" not in whole.text
    assert "all_reduce" not in whole.text
    assert "all_reduce" in model_of(net).compile(CHIPS, "place net on G:\n  chip: ffn\n").text


def test_the_example():
    r = subprocess.run([sys.executable, "examples/two_chips.py"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    assert r.stdout == model_of(mlp).compile(two_chips.TOPOLOGY, two_chips.PLACEMENT).text


# ---------------- mistakes ----------------


def said(f, topology, placement=None) -> str:
    with pytest.raises(ModelError) as e:
        model_of(f).compile(topology, placement)
    return str(e.value).strip()


def wrong[tok, hidden, ffn](x: {tok, hidden}, w: {hidden, ffn}) -> {tok, hidden}:
    return silu(dot(x, w, over=hidden))


def soft[tok, hidden](x: {tok, hidden}):
    return softmax(x, over=hidden)


TOPOLOGY = "level chip device\nlevel node = chip x 2  nvswitch bw=900\n"
IN_TOPOLOGY = """\
<topology>:2:18: expected ' × ', found ' x 2 nvswitch bw=900'
  | level node = chip x 2  nvswitch bw=900
  |                  ^"""


def test_a_mistake_in_each_text():
    text = said(wrong, TOPOLOGY, "place wrong G:\n")
    model, rest = text.split("\n<topology>", 1)
    first, *lines = model.split("\n")
    assert re.fullmatch(r".*test_compile\.py:\d+:12: the result of wrong should be \{tok, hidden\}, but is \{tok, ffn\}", first)
    assert lines[:2] == ["  | return silu(dot(x, w, over=hidden))", "  |        " + "^" * 28]
    assert "<topology>" + rest == IN_TOPOLOGY + "\n<placement>:1:13: expected 'on', found 'G:'\n  | place wrong G:\n  |             ^"


def test_a_mistake_in_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.topo.moonlet").write_text(TOPOLOGY.replace("\n", "\r\n"), encoding="utf-8", newline="")
    assert said(mlp, Path("a.topo.moonlet")) == IN_TOPOLOGY.replace("<topology>", "a.topo.moonlet")
    (tmp_path / "a.place.moonlet").write_text("place mlp on G:\n  chip: fnn\n", encoding="utf-8")
    assert said(mlp, CHIPS, tmp_path / "a.place.moonlet") == (
        "a.place.moonlet:2:9: there is no axis fnn in mlp\n  | chip: fnn\n  |       ^^^\n  help: did you mean ffn?"
    )


def test_a_mistake_in_a_whole_line():
    text = said(mlp, "level chip device\n  level tile device  # again\n")
    assert text == "<topology>:2:3: there are two device levels\n  | level tile device  # again\n  | " + "^" * 17


def test_a_mistake_in_no_line():
    assert said(mlp, "") == "<topology>: missing line 'level <name> device'"
    # the compiler does not say where in the model this is
    assert said(soft, CHIPS, "place soft on G:\n  chip: hidden\n").startswith("<placement>: soft: the placement does not fit softmax")


def test_warnings():
    def f[tok, hidden](x: {tok, hidden}, y: {tok}):
        return silu(x)

    system = model_of(f).compile("level chip device\nlevel node = chip × 6  nvswitch bw=900\n", "place f on G:\n  chip: hidden\n")
    assert isinstance(system, System)
    in_model, in_placement = system.warnings
    assert (in_model.place.file, in_model.message) == (__file__, "nothing reads y")
    assert str(in_placement) == (
        "<placement>:2:9: warning: hidden has 4 entries. 2 of the 6 pieces have only padding\n  | chip: hidden\n  |       ^^^^^^"
    )


def test_a_file_name_is_no_text():
    for given in [("a.topo.moonlet",), (CHIPS, "b/a.place.moonlet")]:
        with pytest.raises(TypeError, match=r"write Path\('.*a\.\w+\.moonlet'\)"):
            model_of(mlp).compile(*given)
    with pytest.raises(FileNotFoundError):
        model_of(mlp).compile(Path("a.topo.moonlet"))


def test_deep_text_in_a_thread_with_a_small_stack():
    calls = "".join(f"f{k}(x):\n  return {'silu(' * 30}f{k + 1}(x){')' * 30}\n" for k in range(7))
    text = f"dim t:8\nf(x : {{t}}):\n  return f0(x)\n{calls}f7(x):\n  return x\n"
    out = []
    before = threading.stack_size(256 * 1024)
    try:
        t = threading.Thread(target=lambda: out.append(_native.compile(text, two_chips.TOPOLOGY, "place f on G:\n  chip: t\n")))
        t.start()
    finally:
        threading.stack_size(before)
    t.join()
    assert out[0][1:] == ([], [], [])
    assert out[0][0].count(": silu ") == 210
