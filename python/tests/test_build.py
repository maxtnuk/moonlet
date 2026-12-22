import dataclasses
import enum
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import parts
from show_bad import BAD, said

import moonlet
from moonlet import ModelError, Params, Stack, build, dot, layers, ops, put, rename, silu, softmax, take, top_k

HERE = Path(__file__).parent
EXAMPLES = HERE.parent / "examples"
CRATE = HERE.parents[1] / "crates" / "moonlet-logical" / "examples"
PROGRAM = os.environ.get("MOONLET")
needs_program = unittest.skipUnless(PROGRAM, "MOONLET is not set to the path of the moonlet program")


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


class Text(unittest.TestCase):
    maxDiff = None

    def test_mlp(self):
        m = build(mlp, THF)
        self.assertEqual(m.name, "mlp")
        self.assertEqual(
            m.text,
            "dim tok:8, hidden:4, ffn:16\n\n"
            "params Mlp:\n  gate : {hidden, ffn}\n  up   : {hidden, ffn}\n  down : {ffn, hidden}\n\n"
            "mlp(x : {tok, hidden}, p : Mlp) -> {tok, hidden}:\n"
            "  h = silu(x *[hidden] p.gate) * (x *[hidden] p.up)\n"
            "  return h *[ffn] p.down\n",
        )

    def test_loops_over_layers_stay(self):
        t = build(loops, THF | {"layer": 5}, n=2).text
        self.assertEqual(body(t, "loops")[1:], [
            "x = repeat step over layer[0..1] (x, p.layers)",
            "x = mlp(x, p.layers[layer=2])",
            "x = step(x, p.layers[layer=3])",
            "x = mlp(x, p.layers[layer=4])",
            "x = repeat step over layer[4..4] (x, p.layers)",
            "return x",
        ])
        self.assertNotIn("[0.", build(loops, THF | {"layer": 5}, n=0).text)

    def test_stack_as_input(self):
        t = build(stack_as_input, THF | {"layer": 3}).text
        self.assertEqual(body(t, "inner_loop")[1:], ["x = repeat step over layer (x, all)", "return x"])
        self.assertEqual(body(t, "stack_as_input")[1:], ["x = inner_loop(x, p.layers)", "q = p.layers[layer=1]", "return mlp(x, q)"])

    def test_a_setting_makes_two_functions(self):
        t = build(one_layer_twice, THF | {"layer": 3}).text
        self.assertEqual(body(t, "one_layer_twice")[1:3], ["x = repeat step over layer (x, p.layers)", "x = repeat step_2 over layer (x, p.layers)"])
        self.assertEqual(body(t, "step_2")[1:], ["return silu(x)"])

    def test_other_axes(self):
        t = build(two, THF | {"wide": 32}).text
        self.assertIn("  b     : Mlp(ffn=wide)\n", t)
        self.assertIn("  back  : Lin(ffn=wide, wide=ffn)\n", t)
        self.assertIn("mlp(x, p.a) + mlp(x, p.b, ffn=wide)", t)
        self.assertIn("return lin(lin(x, p), q, wide=ffn, ffn=wide)", t)
        self.assertIn("z = there_and_back(lin(y, p.there), p.back, p.there, ffn=wide, wide=ffn)", t)
        self.assertEqual(len(re.findall(r"^there_and_back", t, re.M)), 1)

    def test_inner_axes_do_not_collide(self):
        t = build(attends, {"t": 4, "ctx": 9, "h": 3}).text
        self.assertIn("k = rename(y, ctx -> t_2)", t)  # t is an axis of the input
        self.assertIn("k = rename(x, t -> t_3)", t)  # t_2 has another size

    def test_cache_and_top_k(self):
        t = build(cache, {"tok": 4, "ctx": 9, "h": 3}).text
        self.assertIn("kc = kc[ctx=slot <- k]", t)
        self.assertIn("rename(kc, ctx -> t where t <= slot[tok])", t)
        self.assertIn("v, i = top_k(x, over=hidden, k=best:2)", build(best_of, TH, k=2).text)

    def test_settings(self):
        self.assertEqual(body(build(by_kind, TH, cfg=Config(Kind.PLAIN)).text, "by_kind")[1:], ["return x + silu(x)"])
        deep = body(build(by_kind, TH, cfg=Config(Kind.DEEP, 2)).text, "by_kind")[1:]
        self.assertEqual(deep, ["x = silu(x)", "x = x + x"] * 2 + ["return x"])
        self.assertEqual(body(build(by_kind, TH, cfg=Config(Kind.PLAIN), f=parts.kept).text, "by_kind")[1:], ["return x + kept(x)"])

    def test_one_setting_changes_the_layers(self):
        mixed = load(EXAMPLES / "mixed.py", "mixed")
        dense, moe = (build(mixed.net, mixed.SIZES, cfg=mixed.Config(moe=b)).text for b in (False, True))
        self.assertNotIn("expert", dense)
        self.assertNotIn("moe_layer", dense)
        self.assertIn("params Moe:", moe)
        self.assertIn("x = repeat moe over moe_layer (x, p.back)", moe)

    def test_same_names_in_two_files(self):
        t = build(two_files, THF).text
        self.assertIn("q : Mlp_2", t)
        self.assertIn("return mlp(x, p) + mlp_2(x, q)", t)
        self.assertIn("params Mlp_2:\n  w    : {hidden, ffn}", t)

    def test_an_operation_keeps_its_name(self):
        def f[tok, hidden](x: {tok, hidden}):
            return softmax(parts.softmax(x), over=hidden)

        t = build(f, TH).text
        self.assertIn("softmax_(x):\n  return softmax(x, over=hidden)", t)
        self.assertIn("return softmax(softmax_(x), over=hidden)", t)

    def test_layers_are_not_called_like_operations(self):
        here = {n for n, v in vars(layers).items() if isinstance(v, types.FunctionType) and v.__module__ == layers.__name__}
        self.assertEqual(here, {n for n in layers.__all__ if n.islower()})
        self.assertEqual(here & {*ops.NAMES, *ops.ALL.values()}, set())
        llama = load(EXAMPLES / "llama.py", "llama")
        written = set(re.findall(r"^(\w+)\(", build(llama.model, llama.SIZES).text, re.M))
        self.assertEqual(written, here | {"model"})  # so check() below sees all of them

    def test_always_the_same_text(self):
        code = (
            "import sys; sys.path[:0] = [%r, %r]\n"
            "import mixed, test_build as t, moonlet\n"
            "print(moonlet.build(mixed.net, mixed.SIZES, cfg=mixed.Config(True)).text)\n"
            "print(moonlet.build(t.two, t.THF | {'wide': 32}).text)\n"
            "try: moonlet.build(t.mlp, {'a': 1, 'b': 2}, c=1, d=2)\n"
            "except moonlet.ModelError as e: print(e)\n" % (str(EXAMPLES), str(HERE))
        )
        out = {subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONHASHSEED": str(n)}, capture_output=True, check=True).stdout for n in range(6)}
        self.assertEqual(len(out), 1)


class Source(unittest.TestCase):
    """Where the source of a function comes from, and what it uses from outside."""

    def fails(self, *with_: str, f, sizes=TH, **settings) -> ModelError:
        with self.assertRaises(ModelError) as e:
            build(f, sizes, **settings)
        for w in with_:
            self.assertIn(w, str(e.exception))
        return e.exception

    def test_typed_in(self):
        space = {"__name__": "__main__"}
        exec("from moonlet import silu\ndef f[tok](x: {tok}):\n  return silu(x)\n", space)
        self.fails("the function f has no source file", "write it in a .py file", f=space["f"])

    def test_typed_into_python(self):
        code = "from moonlet import *\ndef f[tok](x: {tok}):\n  return silu(x)\n\nbuild(f, {'tok': 2})\n"
        r = subprocess.run([sys.executable, "-i", "-q"], input=code, capture_output=True, text=True)
        self.assertIn("the function f has no source file", r.stderr)

    def test_lambda_and_objects(self):
        self.fails("is a lambda", f=lambda x: x)
        self.fails("build needs a function", f=3)
        self.fails("build needs a function", f=Mlp)

    def test_file_changed_after_import(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "changes.py")
            text = "from moonlet import Params, dot, silu\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return silu(x)\n"
            p.write_text(text)
            m = load(p, "changes")
            build(m.f, {"tok": 2})
            p.write_text(text.replace("silu(x)", "x + x  "))
            self.fails("the function f is not what", "Start Python again", f=m.f, sizes={"tok": 2})
            p.write_text(text.replace("w:", "v:"))
            self.fails("the class P is not what", f=m.f, sizes={"tok": 2})
            p.write_text("(" + text)
            self.fails("is not valid Python now", f=m.f, sizes={"tok": 2})
            p.write_text("# a line more\n" + text)
            self.fails("is not what", f=m.f, sizes={"tok": 2})
            p.unlink()
            self.fails("cannot be read", f=m.f, sizes={"tok": 2})

    def test_annotations_kept_as_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "future.py")
            text = "from __future__ import annotations\nfrom moonlet import Params, dot\nclass P[tok](Params):\n    w: {tok}\ndef f[tok](x: {tok}, p: P[tok]):\n    return x * p.w\n"
            p.write_text(text)
            m = load(p, "future")
            self.assertIn("return x * p.w", build(m.f, {"tok": 2}).text)
            p.write_text(text.replace("    w: {tok}", "    v: {tok}"))
            self.fails("the class P is not what", f=m.f, sizes={"tok": 2})

    def test_decorators(self):
        # the function is what counts: one that a decorator gives back as it is can be read
        self.assertIn("return silu(x)", build(parts.kept, TH).text)
        self.fails("* and ** cannot be used in the head", "decorator", f=parts.wrapped)

    def test_from_outside(self):
        self.assertEqual(body(build(from_outside, TH).text, "from_outside")[1:], ["x = silu(x)"] * 2 + ["return x"])
        self.fails("CHANGES comes from outside of list_from_outside and can change: it is a list", f=list_from_outside)
        self.assertEqual(body(build(parts.scaled(3), TH).text, "inner")[1:], ["x = silu(x)"] * 3 + ["return x"])
        self.fails("rounds comes from outside of inner and can change", f=parts.scaled([3]))

    def test_defaults(self):
        self.fails("the default of sizes can change: it is a list", f=bad_default)
        self.assertIn("return x", build(bad_default, TH, sizes=[2]).text)

    def test_settings_that_change_later(self):
        cfg = Config(Kind.DEEP, 1)
        m = build(by_kind, TH, cfg=cfg)
        before = m.text
        cfg.rounds = 5
        self.assertEqual(m.text, before)
        self.assertNotEqual(build(by_kind, TH, cfg=cfg).text, before)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            m.text = ""

    def test_operations_cannot_be_run(self):
        with self.assertRaisesRegex(TypeError, "dot is not computed by Python"):
            dot(1, 2, over=3)
        with self.assertRaisesRegex(TypeError, "Give the function"):
            Mlp()


class Mistakes(unittest.TestCase):
    maxDiff = None

    def test_bad(self):
        names = sorted(p.stem for p in BAD.glob("*.py"))
        self.assertGreater(len(names), 15)
        for name in names:
            if name.startswith("checked_") and not PROGRAM:
                continue
            with self.subTest(name), unittest.mock.patch.object(moonlet.Model, "check", lambda self: ()) if not PROGRAM else self.subTest():
                self.assertEqual(said(name), (BAD / f"{name}.txt").read_text())

    def test_the_layer_and_the_value_have_one_name(self):
        with self.assertRaisesRegex(ModelError, "x is the layer, and also"):
            build(layer_named_x, THF | {"layer": 3})

    def test_very_long_formula(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "long.py")
            p.write_text("def f[tok](x: {tok}):\n    return " + " + ".join(["x"] * 3000) + "\n")
            with self.assertRaises(ModelError):
                build(load(p, "long").f, {"tok": 2})

    def test_program_not_found(self):
        with self.assertRaisesRegex(FileNotFoundError, "nothing was checked"):
            build(mlp, THF).check("no-such-program")


class Places(unittest.TestCase):
    def test_source(self):
        m = build(mlp, THF)
        n = next(i for i, l in enumerate(m.text.split("\n"), 1) if "p.up" in l)
        line = m.text.split("\n")[n - 1]
        at = m.source(n, line.index("p.up") + 2)
        self.assertEqual(at.text[at.column - 1 : at.end - 1], "p.up")
        at = m.source(n, line.index(" * ") + 2)
        self.assertEqual(at.text[at.column - 1 : at.end - 1], at.text.split(" = ")[1])
        self.assertTrue(m.source(n).text.startswith("    h = silu("))
        self.assertIsNone(m.source(2))
        self.assertIsNone(m.source(999))


class Readme(unittest.TestCase):
    def test_examples(self):
        text = (HERE.parent / "README.md").read_text()
        blocks = re.findall(r"```(\w+)\n(.*?)```", text, re.S)
        self.assertEqual(blocks[0], ("python", (EXAMPLES / "mlp.py").read_text()))
        shown = [b for kind, b in blocks if kind == "console" and b.startswith("$ python ")]
        self.assertEqual(len(shown), 2)
        for b in shown:
            command, out = b.split("\n", 1)
            path = os.pathsep.join([str(HERE.parent / "src"), os.environ.get("PYTHONPATH", "")])
            r = subprocess.run([sys.executable, *command.split()[2:]], cwd=HERE.parent, env=os.environ | {"PYTHONPATH": path}, capture_output=True, encoding="utf-8")
            self.assertEqual(r.stdout, out)


class Checked(unittest.TestCase):
    """With the moonlet program."""

    MODELS = [
        (mlp, THF, {}),
        (loops, THF | {"layer": 5}, {"n": 2}),
        (one_layer_twice, THF | {"layer": 3}, {}),
        (two, THF | {"wide": 32}, {}),
        (attends, {"t": 4, "ctx": 9, "h": 3}, {}),
        (stack_as_input, THF | {"layer": 3}, {}),
        (cache, {"tok": 4, "ctx": 9, "h": 3}, {}),
        (by_kind, TH, {"cfg": Config(Kind.DEEP, 2)}),
        (two_files, THF, {}),
    ]

    @needs_program
    def test_no_mistakes(self):
        for f, sizes, settings in self.MODELS:
            with self.subTest(f.__name__):
                warnings = {w.message.split(" p_")[0] for w in build(f, sizes, **settings).check()}
                self.assertEqual(warnings, {"nothing reads"} if f is one_layer_twice else set())

    @needs_program
    def test_canonical_form(self):
        for f, sizes, settings in self.MODELS:
            with self.subTest(f.__name__), tempfile.TemporaryDirectory() as d:
                m = build(f, sizes, **settings)
                m.save(Path(d, "m"))
                r = subprocess.run([PROGRAM, "logical", "--format", str(Path(d, "m"))], capture_output=True, encoding="utf-8", check=True)
                self.assertEqual(r.stdout, m.text)

    @needs_program
    def test_warning(self):
        def f[tok, hidden](x: {tok, hidden}, y: {tok}):
            return x

        (w,) = build(f, TH).check()
        self.assertTrue(w.warning)
        self.assertEqual((w.message, w.place.text[w.place.column - 1 : w.place.end - 1]), ("nothing reads y", "y: {tok}"))

    @needs_program
    def test_llama_is_the_one_of_the_crate(self):
        llama = load(EXAMPLES / "llama.py", "llama")
        r = subprocess.run([PROGRAM, "logical", str(CRATE / "llama3-8b.logical.moonlet")], capture_output=True, encoding="utf-8", check=True)
        # the program warns of functions that are called like one of its operations
        self.assertEqual(build(llama.model, llama.SIZES).check(), ())
        want = meaning(r.stdout)
        self.assertEqual(meaning(build(llama.model, llama.SIZES, causal=False).flat()), want)
        self.assertNotEqual(meaning(build(llama.model, llama.SIZES, causal=True).flat()), want)
        # the comparison sees two weights of the same shape that are swapped
        swapped = r.stdout.replace("p_mlp_up", "?").replace("p_mlp_gate", "p_mlp_up").replace("?", "p_mlp_gate")
        self.assertNotEqual(meaning(swapped.replace("p_layers_mlp_up", "?").replace("p_layers_mlp_gate", "p_layers_mlp_up").replace("?", "p_layers_mlp_gate")), want)


def meaning(flat: str) -> list[str]:
    """Each function of flat text as one formula, in which no name of a computed value occurs."""
    out = []
    for f in re.split(r"\n\n+", flat.strip()):
        head, lines = re.match(r"(.*?\)):\n(.*)", f, re.S).groups()
        known = {n: n for n in re.findall(r"(\w+) : \{", head)}
        for line in lines.strip().split("\n"):
            line = line.strip()
            if line.startswith("return "):
                out.append(re.sub(r"\s+", " ", head.split("(", 1)[1]) + known[line[7:]])
                break
            name, value = line.split(" = ", 1)
            known[name] = "(" + re.sub(r"\w+", lambda m: known.get(m[0], m[0]), value) + ")"
    return out


if __name__ == "__main__":
    unittest.main()
