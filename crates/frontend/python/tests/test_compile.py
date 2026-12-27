"""Compiling for several devices: the files of `moonlet compile`, and mistakes in all three texts."""

import pickle
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from helpers import SIZES
from models import Mlp, Net, mlp, step

from moonlet import _native
from moonlet.dtypes import bf16, f32
from moonlet.errors import ModelError
from moonlet.model import Model, Plan, build
from moonlet.ops import dot, flatten, position, rename, silu, softmax, take, unflatten
from moonlet.placement import Placement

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
    """The file that a comment of the placement names: `# model: ` or `# topology: `."""
    (name,) = re.findall(rf"^# \w+: (\S+\.{kind}\.moonlet)", placement.read_text(encoding="utf-8"), re.MULTILINE)
    return placement.parent / name


# ---------------- the same files ----------------

# The tests of the compiler compare these files with what it makes.
ALL = sorted(p.name.split(".")[0] for p in SYSTEMS.glob("*.system.moonlet"))


@pytest.mark.parametrize("name", ALL)
def test_the_systems_of_the_compiler(name):
    place = SYSTEMS / f"{name}.place.moonlet"
    texts = [p.read_text(encoding="utf-8") for p in (used(place, "logical"), used(place, "topo"), place)]
    text, *problems, gathers, _ = _native.compile(*texts, True)
    assert all(p.warning for found in problems for p in found) and not gathers
    assert text == (SYSTEMS / f"{name}.system.moonlet").read_text(encoding="utf-8")


@pytest.mark.parametrize("compare", [True, False])
def test_the_result_is_compared_with_the_model(compare):
    place = SYSTEMS / "product-ffn.place.moonlet"
    system = Placement(model_of(product), used(place, "topo"), place).compile(compare=compare)
    assert system.text == (SYSTEMS / "product-ffn.system.moonlet").read_text(encoding="utf-8")
    assert not system.warnings


# one level; two levels and padding; stages
@pytest.mark.parametrize("name", ["product-ffn", "padded", "stages"])
def test_the_same_from_python(name, tmp_path):
    place = SYSTEMS / f"{name}.place.moonlet"
    topology = used(place, "topo")
    system = Placement(model_of(product), topology, place).compile()
    system.save(tmp_path / "a.system.moonlet")
    assert (tmp_path / "a.system.moonlet").read_bytes() == (SYSTEMS / f"{name}.system.moonlet").read_bytes()
    texts = Placement(model_of(product), topology.read_text(encoding="utf-8"), place.read_text(encoding="utf-8")).compile()
    assert texts.text == system.text
    assert pickle.loads(pickle.dumps(system)) == system


def test_without_a_placement_nothing_is_divided():
    whole = Placement(model_of(net), CHIPS).compile()
    assert whole == Placement(model_of(net), CHIPS, "place net on G:\n").compile()
    assert "/chip" not in whole.text
    assert "all_reduce" not in whole.text
    assert "all_reduce" in Placement(model_of(net), CHIPS, "place net on G:\n  chip: ffn\n").compile().text


def every_second[tok, hidden, j, r, cell](x: {tok, hidden}):
    y = unflatten(x, tok, to=(j, r), sizes=(..., 2))
    z = take(y, 0, over=r)
    return flatten(z, (j, hidden), to=cell)


def test_axes_that_are_made_on_the_way():
    model = build(every_second, {"tok": 8, "hidden": 4})
    text = Placement(model, CHIPS, "place every_second on G:\n  chip: tok\n").compile().text
    for line in (
        "unflatten x[tok/chip, hidden] tok→j:4,r:2 → y : {j:4/chip, r:2, hidden:4}",
        "select y[j/chip, r, hidden] axis=r index=0 → z : {j:4/chip, hidden:4}",
        "flatten z[j/chip, hidden] j,hidden→cell → every_second.s : {cell:16/chip}",
    ):
        assert line in text


def test_the_example():
    r = subprocess.run([sys.executable, "examples/two_chips.py"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    assert r.stdout == Placement(model_of(mlp), CHIPS, "place mlp on G:\n  chip: ffn\n").compile().text


# ---------------- mistakes ----------------


def said(f, topology, placement=None) -> str:
    with pytest.raises(ModelError) as e:
        Placement(model_of(f), topology, placement).compile()
    return str(e.value).strip()


def wrong[tok, hidden](x: {tok, hidden} @ bf16) -> {tok, hidden} @ f32:
    # `build` says nothing about it, because only the checker of the text knows the element types
    return silu(x)


def soft[tok, hidden](x: {tok, hidden}):
    return softmax(x, over=hidden)


def turned[tok, hidden, outer, inner](x: {tok, hidden}):
    y = unflatten(x, hidden, to=(outer, inner), sizes=(2, ...))
    return flatten(y, (inner, outer), to=hidden)


TOPOLOGY = "level chip device\nlevel node = chip * 2  nvswitch bw=900\n"
IN_TOPOLOGY = """\
<topology>:2:18: expected ` × ` or ` x `, found ` * 2 nvswitch bw=900`
  | level node = chip * 2  nvswitch bw=900
  |                  ^"""


def test_mistakes_in_the_model_and_the_placement():
    first, *lines = said(wrong, CHIPS, "place wrong G:\n").split("\n")
    assert re.fullmatch(r".*test_compile\.py:\d+:12: the result of `wrong` should be `f32`, but is `bf16`", first)
    assert lines[:2] == ["  | return silu(x)", "  |        ^^^^^^^"]
    assert lines[-3:] == ["<placement>:1:13: expected `on`, found `G:`", "  | place wrong G:", "  |             ^"]


def meets_itself[tok, hidden](x: {tok, hidden}):
    return take(x, position(tok), over=tok)


def with_another_name[tok, hidden, new](x: {tok, hidden}):
    ids = position(tok)
    return take(x, rename(ids, tok, to=new), over=tok)


def test_ids_with_the_axis_that_is_looked_up():
    _, *lines = said(meets_itself, CHIPS).split("\n")
    assert lines == [
        "  | return take(x, position(tok), over=tok)",
        "  |        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
        "  ids   {tok}",
        "         ^^^",
        "  help: give it another name first: `rename(ids, tok, to=<new axis>)`",
    ]
    model = build(with_another_name, {"tok": 8, "hidden": 4})
    assert Placement(model, CHIPS, None).compile().warnings == ()


def test_a_mistake_in_a_topology():
    # it is found before the others, because it is a value of its own
    assert said(wrong, TOPOLOGY, "place wrong G:\n") == IN_TOPOLOGY


def test_a_mistake_in_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.topo.moonlet").write_text(TOPOLOGY.replace("\n", "\r\n"), encoding="utf-8", newline="")
    assert said(mlp, Path("a.topo.moonlet")) == IN_TOPOLOGY.replace("<topology>", "a.topo.moonlet")
    (tmp_path / "a.place.moonlet").write_text("place mlp on G:\n  chip: fnn\n", encoding="utf-8")
    assert said(mlp, CHIPS, tmp_path / "a.place.moonlet") == (
        "a.place.moonlet:2:9: there is no axis `fnn` in `mlp`\n  | chip: fnn\n  |       ^^^\n  help: did you mean `ffn`?"
    )


def test_a_mistake_in_a_whole_line():
    text = said(mlp, "level chip device\n  level tile device  # again\n")
    assert text == "<topology>:2:3: there are two device levels\n  | level tile device  # again\n  | " + "^" * 17


def test_a_mistake_in_no_line():
    assert said(mlp, "") == "<topology>: missing line `level <name> device`"


def scores[tok, hidden](x: {tok, hidden}):
    return x + turned(silu(x))


def gathers[tok, hidden](x: {tok, hidden}):
    return x + soft(silu(x))


def several[tok, hidden](x: {tok, hidden}):
    return x + x, silu(x)


def block[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return scores(step(x, p))


def layered[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = block(x, q)
    return x


HELP = "  help: divide `inner` instead of `outer`, or a device would have several separate runs of cells"


def test_a_computation_that_cannot_be_divided(tmp_path, monkeypatch):
    first, *lines = said(scores, CHIPS, "place scores on G:\n  # all of it\n  chip: hidden\n").split("\n")
    assert re.match(r".*test_compile\.py:\d+:12: the placement does not fit `flatten`: `outer` is split, but `inner` before it", first)
    assert lines[:3] == ["  | return flatten(y, (inner, outer), to=hidden)", "  |        " + "^" * 37, HELP]
    assert re.fullmatch(r"  in turned, called in .*test_compile\.py:\d+: return x \+ turned\(silu\(x\)\)", lines[3])
    assert lines[4:] == ["  divided in <placement>:3: chip: hidden"]
    # the placement is a file
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.place.moonlet").write_text("place scores on G:\r\n  chip: x.hidden\r\n", encoding="utf-8", newline="")
    assert said(scores, CHIPS, tmp_path / "a.place.moonlet").endswith("\n  divided in a.place.moonlet:2: chip: x.hidden")


def test_what_is_gathered():
    system = Placement(model_of(gathers), CHIPS, "place gathers on G:\n  chip: hidden\n").compile()
    (g,) = system.gathers
    cells = SIZES["tok"] * SIZES["hidden"]
    assert (g.axes, g.levels, g.at_most, g.repeated) == (("hidden",), ("chip",), False, False)
    assert (g.received, g.held) == (cells * 4 // 2, cells * 4)
    first, *lines = str(g).split("\n")
    assert re.fullmatch(
        rf".*test_compile\.py:\d+:12: note: `hidden` is gathered over `chip`, because this step cannot read its pieces.* and holds {g.held}",
        first,
    )
    assert lines[:2] == ["  | return softmax(x, over=hidden)", "  |        " + "^" * 23] and g.line is None
    assert re.fullmatch(r"  in soft, called in .*test_compile\.py:\d+: return x \+ soft\(silu\(x\)\)", lines[2])
    # it is no warning, and not a part of the text
    assert not system.warnings and "note" not in system.text
    assert not Placement(model_of(gathers), CHIPS, "place gathers on G:\n  chip: tok\n").compile().gathers


def test_a_computation_in_layers():
    with pytest.raises(ModelError) as e:
        Placement(model_of(layered), CHIPS, "place layered on G:\n  chip: hidden\n").compile()
    (p,) = e.value.problems
    assert p.place.text.strip() == "return flatten(y, (inner, outer), to=hidden)"
    assert [(name, at.text.strip()) for name, at in p.calls] == [
        ("turned", "return x + turned(silu(x))"),
        ("scores", "return scores(step(x, p))"),
        ("block", "x = block(x, q)"),
    ]
    assert [(at.file, at.line) for at in p.divided] == [("<placement>", 2)]
    # the text alone goes to another process, and the places too
    with pytest.raises(ModelError) as again:
        Placement(pickle.loads(pickle.dumps(model_of(layered))), CHIPS, "place layered on G:\n  chip: hidden\n").compile()
    assert str(again.value) == str(e.value)


def test_a_model_that_no_placement_fits():
    # nobody wrote the placement, so nothing is said about it
    text = said(several, CHIPS)
    first = text.split("\n")[0]
    assert re.fullmatch(r".*test_compile\.py:\d+:5: `several` returns several values, and result 1 has no name in it", first)
    assert "<placement>" not in text


def test_a_bandwidth_need_not_be_whole():
    def f[tok](x: {tok}):
        return silu(x)

    topology = "level chip device\nlevel node = chip × 2  eth bw={}\n"
    system = Placement(model_of(f), topology.format("0.1250"), "place f on G:\n  chip: tok\n").compile()
    assert "  level node = chip × 2  eth bw=0.125\n" in system.text


def test_warnings():
    def f[tok, hidden](x: {tok, hidden}, y: {tok}):
        return silu(x)

    system = Placement(
        model_of(f), "level chip device\nlevel node = chip × 6  nvswitch bw=900\n", "place f on G:\n  chip: hidden\n"
    ).compile()
    assert isinstance(system, Plan)
    in_model, in_placement = system.warnings
    assert (in_model.place.file, in_model.message) == (__file__, "nothing reads `y`")
    assert str(in_placement) == (
        "<placement>:2:9: warning: `hidden` has 4 entries for 6 chips, so 2 chips have only padding, which is in no result\n  | chip: hidden\n  |       ^^^^^^"
    )


def test_a_file_name_is_no_text():
    for given in [("a.topo.moonlet",), (CHIPS, "b/a.place.moonlet")]:
        with pytest.raises(TypeError, match=r"write `Path\('.*a\.\w+\.moonlet'\)`"):
            Placement(model_of(mlp), *given).compile()
    with pytest.raises(FileNotFoundError):
        Placement(model_of(mlp), Path("a.topo.moonlet")).compile()


def test_deep_text_in_a_thread_with_a_small_stack():
    calls = "".join(f"f{k}(x):\n  return {'silu(' * 30}f{k + 1}(x){')' * 30}\n" for k in range(7))
    text = f"dim t:8\nf(x : {{t}}):\n  return f0(x)\n{calls}f7(x):\n  return x\n"
    out = []
    before = threading.stack_size(256 * 1024)
    try:
        t = threading.Thread(
            target=lambda: out.append(_native.compile(text, CHIPS.read_text(encoding="utf-8"), "place f on G:\n  chip: t\n", True))
        )
        t.start()
    finally:
        threading.stack_size(before)
    t.join()
    assert out[0][1:] == ([], [], [], [], [])
    assert out[0][0].count(": silu ") == 210


# ---------------- links without a switch ----------------

RING = "level core device\nlevel board = core × 4  wire bw=100  ring\n"


@pytest.mark.parametrize("shape", ["ring", "line", "full"])
def test_links_without_a_switch(shape):
    system = Placement(model_of(product), RING.replace("ring", shape), "place product on G:\n  core: hidden\n").compile()
    assert f"  level board = core × 4  wire bw=100  {shape}\n" in system.text
    assert "  wire:ar1: all_reduce product.p group=core op=sum order=[0 1 2 3]" in system.text


def test_an_edge_ring_with_the_kind_of_its_level():
    edges = "".join(f"edge core[{k}] — core[{(k + 1) % 4}]  wire bw=100  replace board\n" for k in range(4))
    text = said(product, RING.replace("  ring", "") + edges)
    assert text.startswith("<topology>: links that replace those of `board` need another name than `wire`")
    assert (
        "evenly: `edge core[0] — core[1]  wire bw=100  replace board`\n" in text
        and "`full`: `level board = core × 4  wire bw=100  ring`" in text
    )
