import dataclasses
import enum
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

import parts
import pytest
from show_bad import MODELS, expected, said

from moonlet import ModelError, Params, Stack, _native, build, dot, layers, ops, put, rename, silu, softmax, top_k

HERE = Path(__file__).parent
EXAMPLES = HERE.parent / "examples"
CRATE = HERE.parents[1] / "moonlet-logical" / "examples"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def body(text: str, name: str) -> list[str]:
    """The lines of one function."""
    lines = text.split("\n")
    at = next(i for i, l in enumerate(lines) if l.startswith(name + "("))
    end = next(i for i in range(at, len(lines)) if lines[i].startswith("  return"))
    return [l.strip() for l in lines[at : end + 1]]


# ---------------- models ----------------


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


class Lin[a, b](Params):
    w: {a, b}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    """Text at the beginning is left out."""
    h = silu(dot(x, p.gate, over=hidden)) * dot(x, p.up, over=hidden)
    return dot(h, p.down, over=ffn)


def step[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], on: bool = True) -> {tok, hidden}:
    return x + mlp(x, p) if on else silu(x)


def loops[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer], n: int):
    for q in p.layers[:n]:
        x = step(x, q)
    for i in range(n, len(p.layers)):
        if i % 2:
            x = step(x, p.layers[i])
        else:
            x = mlp(x, p.layers[i])
    for q in p.layers[-1:]:
        x = step(p=q, x=x)
    return x


def one_layer_twice[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for q in p.layers:
        x = step(x, q)
    for q in p.layers:
        x = step(x, q, on=False)
    return x


def inner_loop[tok, hidden, ffn, layer](x: {tok, hidden}, all: Stack[layer, Mlp[hidden, ffn]]) -> {tok, hidden}:
    for q in all:
        x = step(x, q)
    return x


def stack_as_input[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    x = inner_loop(x, p.layers)
    q = p.layers[1]
    return mlp(x, q)


def layer_named_x[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]):
    for x in p.layers:
        x = step(x, x)
    return x


class Two[hidden, ffn, wide](Params):
    a: Mlp[hidden, ffn]
    b: Mlp[hidden, wide]
    there: Lin[ffn, wide]
    back: Lin[wide, ffn]


def lin[t, a, b](x: {t, a}, p: Lin[a, b]) -> {t, b}:
    return dot(x, p.w, over=a)


def there_and_back[tok, a, b](x: {tok, a}, p: Lin[a, b], q: Lin[b, a]) -> {tok, a}:
    return lin(lin(x, p), q)


def two[tok, hidden, ffn, wide](x: {tok, hidden}, p: Two[hidden, ffn, wide]) -> {tok, hidden}:
    x = x + mlp(x, p.a) + mlp(x, p.b)
    y = dot(x, p.a.gate, over=hidden)
    y = there_and_back(y, p.there, p.back)
    z = there_and_back(lin(y, p.there), p.back, p.there)
    return dot(z, p.b.down, over=wide)


def attend[a, b, t, h](x: {a, h}, y: {b, h}) -> {a, h}:
    k = rename(y, b, to=t)
    return dot(softmax(dot(x, k, over=h), over=t), k, over=t)


def itself[tok, h, t](x: {tok, h}) -> {tok, h}:
    k = rename(x, tok, to=t)
    return dot(softmax(dot(x, k, over=h), over=t), k, over=t)


def attends[t, ctx, h](x: {t, h}, y: {ctx, h}) -> {t, h}:
    x = attend(x, y)
    x = itself(x)
    return attend(x, y)


def cache[tok, ctx, h, t](q: {tok, h}, k: {tok, h}, kc: {ctx, h}, slot: {tok}):
    kc = put(kc, slot, k, over=ctx)
    s = dot(q, rename(kc, ctx, to=t, until=slot[tok]), over=h)
    return softmax(s, over=t), kc


def best_of[tok, hidden, best](x: {tok, hidden}, k: int) -> {tok}:
    v, i = top_k(x, over=hidden, k=k, to=best)
    return dot(v, softmax(v, over=best), over=best)


class Kind(enum.Enum):
    PLAIN = 1
    DEEP = 2


@dataclasses.dataclass
class Config:
    kind: Kind
    rounds: int = 1


def by_kind[tok, hidden](x: {tok, hidden}, cfg: Config, f=silu):
    if cfg.kind is Kind.DEEP and cfg.rounds > 0:
        for i, name in enumerate(["a", "b"] * cfg.rounds):
            x = f(x) if name == "a" else x + x
    elif cfg.kind in (Kind.PLAIN,):
        return x + f(x)
    return x


def two_files[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn], q: parts.Mlp[hidden, ffn]):
    return mlp(x, p) + parts.mlp(x, q)


ROUNDS = 2
CHANGES = [2]


def from_outside[tok, hidden](x: {tok, hidden}):
    for i in range(ROUNDS):
        x = silu(x)
    return x


def list_from_outside[tok, hidden](x: {tok, hidden}):
    for i in range(CHANGES[0]):
        x = silu(x)
    return x


def bad_default[tok, hidden](x: {tok, hidden}, sizes=[1]):
    return x


TH = {"tok": 8, "hidden": 4}
THF = TH | {"ffn": 16}


# ---------------- the text ----------------


def test_mlp():
    m = build(mlp, THF)
    assert m.name == "mlp"
    assert (
        m.text == "dim tok:8, hidden:4, ffn:16\n\n"
        "params Mlp:\n  gate : {hidden, ffn}\n  up   : {hidden, ffn}\n  down : {ffn, hidden}\n\n"
        "mlp(x : {tok, hidden}, p : Mlp) -> {tok, hidden}:\n"
        "  h = silu(x *[hidden] p.gate) * (x *[hidden] p.up)\n"
        "  return h *[ffn] p.down\n"
    )


def test_loops_over_layers_stay():
    t = build(loops, THF | {"layer": 5}, n=2).text
    assert body(t, "loops")[1:] == [
        "x = repeat step over layer[0..1] (x, p.layers)",
        "x = mlp(x, p.layers[layer=2])",
        "x = step(x, p.layers[layer=3])",
        "x = mlp(x, p.layers[layer=4])",
        "x = repeat step over layer[4..4] (x, p.layers)",
        "return x",
    ]
    assert "[0." not in build(loops, THF | {"layer": 5}, n=0).text


def test_stack_as_input():
    t = build(stack_as_input, THF | {"layer": 3}).text
    assert body(t, "inner_loop")[1:] == ["x = repeat step over layer (x, all)", "return x"]
    assert body(t, "stack_as_input")[1:] == ["x = inner_loop(x, p.layers)", "q = p.layers[layer=1]", "return mlp(x, q)"]


def test_a_setting_makes_two_functions():
    t = build(one_layer_twice, THF | {"layer": 3}).text
    assert body(t, "one_layer_twice")[1:3] == ["x = repeat step over layer (x, p.layers)", "x = repeat step_2 over layer (x, p.layers)"]
    assert body(t, "step_2")[1:] == ["return silu(x)"]


def test_other_axes():
    t = build(two, THF | {"wide": 32}).text
    assert "  b     : Mlp(ffn=wide)\n" in t
    assert "  back  : Lin(ffn=wide, wide=ffn)\n" in t
    assert "mlp(x, p.a) + mlp(x, p.b, ffn=wide)" in t
    assert "return lin(lin(x, p), q, wide=ffn, ffn=wide)" in t
    assert "z = there_and_back(lin(y, p.there), p.back, p.there, ffn=wide, wide=ffn)" in t
    assert len(re.findall(r"^there_and_back", t, re.MULTILINE)) == 1


def test_inner_axes_do_not_collide():
    t = build(attends, {"t": 4, "ctx": 9, "h": 3}).text
    assert "k = rename(y, ctx -> t_2)" in t  # t is an axis of the input
    assert "k = rename(x, t -> t_3)" in t  # t_2 has another size


def test_cache_and_top_k():
    t = build(cache, {"tok": 4, "ctx": 9, "h": 3}).text
    assert "kc = kc[ctx=slot <- k]" in t
    assert "rename(kc, ctx -> t where t <= slot[tok])" in t
    assert "v, i = top_k(x, over=hidden, k=best:2)" in build(best_of, TH, k=2).text


def test_settings():
    assert body(build(by_kind, TH, cfg=Config(Kind.PLAIN)).text, "by_kind")[1:] == ["return x + silu(x)"]
    deep = body(build(by_kind, TH, cfg=Config(Kind.DEEP, 2)).text, "by_kind")[1:]
    assert deep == ["x = silu(x)", "x = x + x"] * 2 + ["return x"]
    assert body(build(by_kind, TH, cfg=Config(Kind.PLAIN), f=parts.kept).text, "by_kind")[1:] == ["return x + kept(x)"]


def test_one_setting_changes_the_layers():
    mixed = load(EXAMPLES / "mixed.py", "mixed")
    dense, moe = (build(mixed.net, mixed.SIZES, cfg=mixed.Config(moe=b)).text for b in (False, True))
    assert "expert" not in dense
    assert "moe_layer" not in dense
    assert "params Moe:" in moe
    assert "x = repeat moe over moe_layer (x, p.back)" in moe


def test_same_names_in_two_files():
    t = build(two_files, THF).text
    assert "q : Mlp_2" in t
    assert "return mlp(x, p) + mlp_2(x, q)" in t
    assert "params Mlp_2:\n  w    : {hidden, ffn}" in t


def test_an_operation_keeps_its_name():
    def f[tok, hidden](x: {tok, hidden}):
        return softmax(parts.softmax(x), over=hidden)

    t = build(f, TH).text
    assert "softmax_(x):\n  return softmax(x, over=hidden)" in t
    assert "return softmax(softmax_(x), over=hidden)" in t


def test_layers_are_not_called_like_operations():
    here = {n for n, v in vars(layers).items() if isinstance(v, types.FunctionType) and v.__module__ == layers.__name__}
    assert here == {n for n in layers.__all__ if n.islower()}
    assert here & {*ops.ALL.values()} == set()
    llama = load(EXAMPLES / "llama.py", "llama")
    written = set(re.findall(r"^(\w+)\(", build(llama.model, llama.SIZES).text, re.MULTILINE))
    assert written == here | {"model"}  # so check() below sees all of them


def test_always_the_same_text():
    code = (
        f"import sys; sys.path[:0] = [{str(EXAMPLES)!r}, {str(HERE)!r}]\n"
        "import mixed, test_build as t, moonlet\n"
        "print(moonlet.build(mixed.net, mixed.SIZES, cfg=mixed.Config(True)).text)\n"
        "print(moonlet.build(t.two, t.THF | {'wide': 32}).text)\n"
        "try: moonlet.build(t.mlp, {'a': 1, 'b': 2}, c=1, d=2)\n"
        "except moonlet.ModelError as e: print(e)\n"
    )
    out = {
        subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONHASHSEED": str(n)}, capture_output=True, check=True).stdout
        for n in range(6)
    }
    assert len(out) == 1


# ---------------- where the source comes from ----------------


def fails(*with_: str, f, sizes=TH, **settings) -> ModelError:
    with pytest.raises(ModelError) as e:
        build(f, sizes, **settings)
    for w in with_:
        assert w in str(e.value)
    return e.value


def test_typed_in():
    space = {"__name__": "__main__"}
    exec("from moonlet import silu\ndef f[tok](x: {tok}):\n  return silu(x)\n", space)
    fails("the function f has no source file", "write it in a .py file", f=space["f"])


def test_typed_into_python():
    code = "from moonlet import *\ndef f[tok](x: {tok}):\n  return silu(x)\n\nbuild(f, {'tok': 2})\n"
    r = subprocess.run([sys.executable, "-i", "-q"], input=code, capture_output=True, text=True, check=False)
    assert "the function f has no source file" in r.stderr


def test_lambda_and_objects():
    fails("is a lambda", f=lambda x: x)
    fails("build needs a function", f=3)
    fails("build needs a function", f=Mlp)


def test_file_changed_after_import():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d, "changes.py")
        text = "from moonlet import Params, dot, silu\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return silu(x)\n"
        p.write_text(text)
        m = load(p, "changes")
        build(m.f, {"tok": 2})
        p.write_text(text.replace("silu(x)", "x + x  "))
        fails("the function f is not what", "Start Python again", f=m.f, sizes={"tok": 2})
        p.write_text(text.replace("w:", "v:"))
        fails("the class P is not what", f=m.f, sizes={"tok": 2})
        p.write_text("(" + text)
        fails("is not valid Python now", f=m.f, sizes={"tok": 2})
        p.write_text("# a line more\n" + text)
        fails("is not what", f=m.f, sizes={"tok": 2})
        p.unlink()
        fails("cannot be read", f=m.f, sizes={"tok": 2})


def test_annotations_kept_as_text():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d, "future.py")
        text = "from __future__ import annotations\nfrom moonlet import Params, dot\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return x * p.w\n"
        p.write_text(text)
        m = load(p, "future")
        assert "return x * p.w" in build(m.f, {"tok": 2}).text
        p.write_text(text.replace("    w: {tok}", "    v: {tok}"))
        fails("the class P is not what", f=m.f, sizes={"tok": 2})


def test_decorators():
    # the function is what counts: one that a decorator gives back as it is can be read
    assert "return silu(x)" in build(parts.kept, TH).text
    fails("* and ** cannot be used in the head", "decorator", f=parts.wrapped)


def test_from_outside():
    assert body(build(from_outside, TH).text, "from_outside")[1:] == ["x = silu(x)"] * 2 + ["return x"]
    fails("CHANGES comes from outside of list_from_outside and can change: it is a list", f=list_from_outside)
    assert body(build(parts.scaled(3), TH).text, "inner")[1:] == ["x = silu(x)"] * 3 + ["return x"]
    fails("rounds comes from outside of inner and can change", f=parts.scaled([3]))


def test_defaults():
    fails("the default of sizes can change: it is a list", f=bad_default)
    assert "return x" in build(bad_default, TH, sizes=[2]).text


def test_settings_that_change_later():
    cfg = Config(Kind.DEEP, 1)
    m = build(by_kind, TH, cfg=cfg)
    before = m.text
    cfg.rounds = 5
    assert m.text == before
    assert build(by_kind, TH, cfg=cfg).text != before
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.text = ""


def test_operations_cannot_be_run():
    with pytest.raises(TypeError, match="dot is not computed by Python"):
        dot(1, 2, over=3)
    with pytest.raises(TypeError, match="Give the function"):
        Mlp()


# ---------------- mistakes ----------------


@pytest.mark.parametrize("name", MODELS)
def test_bad(name):
    assert said(name) == expected()[name] + "\n"


def test_all_bad_models_are_tried():
    assert list(MODELS) == list(expected())


def test_the_layer_and_the_value_have_one_name():
    with pytest.raises(ModelError, match="x is the layer, and also"):
        build(layer_named_x, THF | {"layer": 3})


def test_very_long_formula():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d, "long.py")
        p.write_text("def f[tok](x: {tok}):\n    return " + " + ".join(["x"] * 3000) + "\n")
        with pytest.raises(ModelError):
            build(load(p, "long").f, {"tok": 2})


def test_names_of_several_bytes():
    def größer[é, 숨은, ffn](x: {é, 숨은}, 가중치: Lin[숨은, ffn]):
        ü: {é, 숨은} = silu(x) + x; ñ: {é, 숨은} = dot(silu(x), 가중치.w, over=숨은)  # fmt: skip
        return ü

    with pytest.raises(ModelError) as e:
        build(größer, {"é": 2, "숨은": 3, "ffn": 4}).check()
    (p,) = e.value.problems
    assert p.message == "ñ should be {é, 숨은}, but is {é, ffn}"
    assert (p.place.text[p.place.column - 1 : p.place.end - 1], p.place.text[: p.place.column - 1][-2:]) == ("ñ", "; ")


# ---------------- places ----------------


def test_source():
    m = build(mlp, THF)
    n = next(i for i, l in enumerate(m.text.split("\n"), 1) if "p.up" in l)
    line = m.text.split("\n")[n - 1]
    at = m.source(n, line.index("p.up") + 2)
    assert at.text[at.column - 1 : at.end - 1] == "p.up"
    at = m.source(n, line.index(" * ") + 2)
    assert at.text[at.column - 1 : at.end - 1] == at.text.split(" = ")[1]
    assert m.source(n).text.startswith("    h = silu(")
    assert m.source(2) is None
    assert m.source(999) is None


# ---------------- the README ----------------


def test_examples():
    text = (HERE.parent / "README.md").read_text()
    blocks = re.findall(r"```(\w+)\n(.*?)```", text, re.DOTALL)
    assert blocks[0] == ("python", (EXAMPLES / "mlp.py").read_text())
    shown = [b for kind, b in blocks if kind == "console" and b.startswith("$ python ")]
    assert len(shown) == 2
    for b in shown:
        command, out = b.split("\n", 1)
        r = subprocess.run([sys.executable, *command.split()[2:]], cwd=HERE.parent, capture_output=True, encoding="utf-8", check=False)
        assert r.stdout == out


# ---------------- operations ----------------


# The functions in `ops` are for editors. The list that counts is the one in Rust.
GRAMMAR = {"dot", "rename", "take", "put"}


def test_same_names():
    assert {*ops.ALL.values()} - GRAMMAR == {name for name, *_ in _native.operations()}
    assert {f.__name__ for f in ops.ALL} == {
        n for n, f in vars(ops).items() if isinstance(f, types.FunctionType) and f.__module__ == ops.__name__
    }


@pytest.mark.parametrize("name, axis, new_axis, results", _native.operations(), ids=lambda v: v if isinstance(v, str) else "")
def test_same_arguments_and_results(name, axis, new_axis, results):
    s = inspect.signature(getattr(ops, name))
    # Python has the size of a new axis and its name in two arguments
    want = ["x", *([axis] if axis else []), *([new_axis, "to"] if new_axis else [])]
    assert list(s.parameters) == want
    out = s.return_annotation
    assert (1 if out is ops.Tensor else len(out.__args__)) == results


RIGHT = [
    pytest.param(mlp, THF, {}, id="mlp"),
    pytest.param(loops, THF | {"layer": 5}, {"n": 2}, id="loops"),
    pytest.param(one_layer_twice, THF | {"layer": 3}, {}, id="one_layer_twice"),
    pytest.param(two, THF | {"wide": 32}, {}, id="two"),
    pytest.param(attends, {"t": 4, "ctx": 9, "h": 3}, {}, id="attends"),
    pytest.param(stack_as_input, THF | {"layer": 3}, {}, id="stack_as_input"),
    pytest.param(cache, {"tok": 4, "ctx": 9, "h": 3}, {}, id="cache"),
    pytest.param(by_kind, TH, {"cfg": Config(Kind.DEEP, 2)}, id="by_kind"),
    pytest.param(two_files, THF, {}, id="two_files"),
]


# ---------------- the checker, which is written in Rust ----------------


@pytest.mark.parametrize("f, sizes, settings", RIGHT)
def test_no_mistakes(f, sizes, settings):
    warnings = {w.message.split(" p_")[0] for w in build(f, sizes, **settings).check()}
    assert warnings == ({"nothing reads"} if f is one_layer_twice else set())


@pytest.mark.parametrize("f, sizes, settings", RIGHT)
def test_canonical_form(f, sizes, settings):
    text = build(f, sizes, **settings).text
    assert _native.canonical(text) == (text, [])


def test_warning():
    def f[tok, hidden](x: {tok, hidden}, y: {tok}):
        return x

    (w,) = build(f, TH).check()
    assert w.warning
    assert (w.message, w.place.text[w.place.column - 1 : w.place.end - 1]) == ("nothing reads y", "y: {tok}")


def test_problems_are_values():
    text = "dim é:4\nf(x : {é}):\n  y = g(x)\n  return y\n\ng(x):\n  return x * größe\n"
    flat, (p,) = _native.flatten(text)
    assert flat is None
    assert (p.warning, p.message, p.place) == (False, "there is no value größe", (7, 14, 5))
    assert p.calls == [("g", (3, 7, 1))]
    assert _native.canonical("f(\n")[0] == None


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


def test_llama_is_the_one_of_the_crate():
    llama = load(EXAMPLES / "llama.py", "llama")
    there, problems = _native.flatten((CRATE / "llama3-8b.logical.moonlet").read_text(encoding="utf-8"))
    assert problems == []
    # there would be a warning for functions that are called like an operation
    assert build(llama.model, llama.SIZES).check() == ()
    want = meaning(there)
    assert meaning(build(llama.model, llama.SIZES, causal=False).flat()) == want
    assert meaning(build(llama.model, llama.SIZES, causal=True).flat()) != want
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
