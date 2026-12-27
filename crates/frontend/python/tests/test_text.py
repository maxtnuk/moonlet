"""The text that comes out, the Python code behind each part of it, and what Rust says about it."""

import os
import pickle
import re
import subprocess
import sys
import threading
from pathlib import Path

import llama
from helpers import text_of
from models import mlp

from moonlet import _native
from moonlet._text import Axis, Call, Document, Function, Hanging, Rows, Section, concat, join
from moonlet._text.render import render
from moonlet.model import Model, UpTo
from moonlet.ops import silu

HERE = Path(__file__).parent
EXAMPLES = Path(llama.__file__).parent
CRATE = HERE.parents[1] / "logical" / "examples"
MLP = {"tok": 8, "hidden": 4, "ffn": 16}


def test_axes_with_another_name_in_a_call():
    ffn, tok, wide = Axis("ffn"), Axis("tok"), Axis("wide")
    f = Function("f", (), "", (), (ffn, tok), {"ffn", "tok"})
    assert Call(f, (wide, tok)).renamed() == {"ffn": "wide"}
    assert Call(f, (ffn, tok)).renamed() == {}
    # `wide` is also a name in a function that `f` calls
    f.used.add("wide")
    assert Call(f, (wide, tok)).renamed() == {"ffn": "wide", "wide": "wide"}


def test_all_of_it():
    assert Model(mlp, MLP).name == "mlp"
    assert (
        text_of(mlp) == "dim tok:8, hidden:4, ffn:16\n\n"
        "params Mlp:\n  gate : {hidden, ffn}\n  up   : {hidden, ffn}\n  down : {ffn, hidden}\n\n"
        "mlp(x : {tok, hidden}, p : Mlp) -> {tok, hidden}:\n"
        "  h = silu(x *[hidden] p.gate) * (x *[hidden] p.up)\n"
        "  return h *[ffn] p.down\n"
    )


def test_how_it_is_shown():
    m = Model(powers, {"tok": UpTo(8)}, n=2)
    assert f"{m}" == m.text
    assert repr(m) == "Model(powers, {'tok': UpTo(max=8)}, n=2)"
    assert eval(repr(m)) == m
    copy = pickle.loads(pickle.dumps(m))
    assert (str(copy), repr(copy)) == (str(m), repr(m))


def powers[tok](x: {tok}, n: int) -> {tok}:
    return x * x if n == 2 else x


def turned[tok, hidden](x: {tok, hidden}) -> {hidden, tok}:
    return silu(x)


def one_open[tok, hidden](x: {tok, hidden}) -> ({hidden, tok}, {tok, ...}):
    y = silu(x)
    return y, x


def test_order_of_a_result():
    assert "turned(x : {tok, hidden}) -> {hidden, tok}:" in text_of(turned)
    flat = [i for i in text_of(one_open).splitlines() if "one_open" in i]
    assert flat == ["one_open(x : {tok, hidden}) -> {hidden, tok}, {tok, hidden}:"]


def test_always_the_same():
    code = (
        f"import sys; sys.path[:0] = [{str(EXAMPLES)!r}, {str(HERE)!r}]\n"
        "import mixed, moonlet, models, test_axes as t\n"
        "print(moonlet.model.Model(mixed.net, mixed.SIZES, cfg=mixed.Config(True)).text)\n"
        "print(moonlet.model.Model(t.two, t.TWO).text)\n"
        "try: moonlet.model.Model(models.mlp, {'a': 1, 'b': 2}, c=1, d=2)\n"
        "except moonlet.errors.ModelError as e: print(e)\n"
    )
    out = {
        subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONHASHSEED": str(n)}, capture_output=True, check=True).stdout
        for n in range(6)
    }
    assert len(out) == 1


# ---------------- places ----------------


def test_source():
    m = Model(mlp, MLP)
    n = next(i for i, l in enumerate(m.text.split("\n"), 1) if "p.up" in l)
    line = m.text.split("\n")[n - 1]
    at = m._source(n, line.index("p.up") + 2)
    assert at.text[at.column - 1 : at.end - 1] == "p.up"
    at = m._source(n, line.index(" * ") + 2)
    assert at.text[at.column - 1 : at.end - 1] == at.text.split(" = ")[1]
    assert m._source(n).text.startswith("    h = silu(")
    assert m._source(2) is None
    assert m._source(999) is None


# ---------------- the checker ----------------


def test_warning():
    def f[tok, hidden](x: {tok, hidden}, y: {tok}):
        return x

    (w,) = Model(f, {"tok": 8, "hidden": 4}).check()
    assert w.warning
    assert (w.message, w.place.text[w.place.column - 1 : w.place.end - 1]) == ("nothing reads `y`", "y: {tok}")


def test_problems_are_values():
    text = "dim é:4\nf(x : {é}):\n  y = g(x)\n  return y\n\ng(x):\n  return x * größe\n"
    flat, (p,) = _native.flatten(text)
    assert flat is None
    assert (p.warning, p.message, p.place) == (False, "there is no value `größe`", (7, 14, 5))
    assert p.calls == [("g", (3, 7, 1))]
    assert _native.canonical("f(\n")[0] is None


def test_deep_text_in_a_thread_with_a_small_stack():
    deep = "silu(" * 30 + "{}" + ")" * 30 + " + x" * 60
    calls = "".join(f"f{k}(x):\n  return {deep.format(f'f{k + 1}(x)')}\n" for k in range(40))
    said = []
    before = threading.stack_size(256 * 1024)
    try:
        t = threading.Thread(
            target=lambda: said.append(_native.flatten(f"dim t:8\nf(x : {{t}}):\n  return f0(x)\n{calls}f40(x):\n  return x\n"))
        )
        t.start()
    finally:
        threading.stack_size(before)
    t.join()
    assert "nested more than 250 deep" in said[0][1][0].message


# ---------------- Llama ----------------


def test_llama_is_the_one_of_the_crate():
    there, problems = _native.flatten((CRATE / "llama3-8b.logical.moonlet").read_text(encoding="utf-8"))
    assert problems == []
    # there would be a warning for functions that are called like an operation
    assert Model(llama.model, llama.SIZES).check() == ()
    want = meaning(there)
    assert meaning(Model(llama.model, llama.SIZES, causal=True).flat()) == want
    assert meaning(Model(llama.model, llama.SIZES, causal=False).flat()) != want
    # the comparison sees two weights of the same shape that are swapped
    swapped = there.replace("p_mlp_up", "?").replace("p_mlp_gate", "p_mlp_up").replace("?", "p_mlp_gate")
    assert (
        meaning(swapped.replace("p_layers_mlp_up", "?").replace("p_layers_mlp_gate", "p_layers_mlp_up").replace("?", "p_layers_mlp_gate"))
        != want
    )


def meaning(flat: str) -> list[str]:
    """Each function of flat text as one formula, in which no name of a computed value occurs."""
    out = []
    for f in re.split(r"\n\n+", flat.strip()):
        head, lines = re.match(r"(.*?\)):\n(.*)", f, re.DOTALL).groups()
        known = {n: n for n in re.findall(r"(\w+) : \{", head)}
        for line in lines.strip().split("\n"):
            line = line.strip()
            if line.startswith("return "):
                out.append(re.sub(r"\s+", " ", head.split("(", 1)[1]) + known[line[7:]])
                break
            name, value = line.split(" = ", 1)
            known[name] = "(" + re.sub(r"\w+", lambda m, known=known: known.get(m[0], m[0]), value) + ")"
    return out


# ---------------- layout ----------------


def test_layout():
    t = concat("f(", join(", ", ["a", concat("b", "=", Axis("tok"))]), ")")
    assert render(t).text == "f(a, b=tok)\n"
    rows = Rows(" : ", (("a", "1"), ("long", "2")))
    assert render(Document((Section("one:", (rows, Section("two:", ("x", "y")))), "z"))).text == (
        "one:\n  a    : 1\n  long : 2\n  two:\n    x\n    y\n\nz\n"
    )
    assert render(Section("none:", (Rows(" : ", ()),))).text == "none:\n"
    long = ["a" * 45, "b" * 45]
    assert render(Hanging("f(", (*long, "c"), "):")).text == f"f({long[0]}, {long[1]}, c):\n"
    assert render(Hanging("f(", (*long, "cccccc"), "):")).text == f"f({long[0]},\n  {long[1]},\n  cccccc):\n"


def test_one_place_decides_the_indent(monkeypatch):
    two = Model(llama.model, llama.SIZES)
    assert two.text
    monkeypatch.setattr("moonlet._text.render.INDENT", " " * 6)
    six = Model(llama.model, llama.SIZES)
    assert six.text == re.sub(r"(?m)^  (?=\w)", " " * 6, two.text) != two.text
    assert six.flat() == two.flat()


def test_text_is_written_when_it_is_needed(monkeypatch):
    m = Model(mlp, MLP)
    written = []
    monkeypatch.setattr("moonlet._plan.model.render", lambda d: written.append(d) or render(d))
    assert not written
    assert m.text == m.text
    assert m._source(1)
    assert len(written) == 1
    copy = pickle.loads(pickle.dumps(m))
    assert copy == m
    assert copy._source(7) == m._source(7)
