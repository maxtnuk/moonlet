"""Compares a .logical.moonlet file with the PyTorch module that it was translated from, on random numbers.

    python check.py example.py model.logical.moonlet [--function mlp] [--example second_call] [--seeds 0 1 2]

It needs PyTorch, NumPy and the command `moonlet` (or --moonlet <file>, or the variable MOONLET). example.py says what to compare:

    from their_code import Attention

    def example():                      # called once for each seed, after torch.manual_seed(seed)
        return Attention(24, 6), (torch.randn(2, 5, 24),)      # a module or a function, its arguments, and a dictionary if some have names

    names = {                           # which input of the model a weight, buffer or argument is, as in moonlet.torch.Recorder
        "wq.weight": "p_wq",            # the weight wq of the group p. An argument x that is x in the model needs no line
        "wo.weight": "p_wo[d, qs]",     # with the axes of the tensor, if the model has them in another order
        "layers.{layer}.up.weight": "p_layers_up",             # one for each layer: p.layers is `Mlp over layer`
        "x": "x[tok, h]",               # also for a tensor that `repeat ... over tok` reads entry by entry, if the shape leaves a choice
    }

    results = ["batch, tok, d"]         # only if asked for: the axes of each result, in the order of the module

What it does:
1. runs the module and the model on one device, and compares shapes and cells, for each seed;
2. does it again with small numbers, because an `eps` does not show in large ones;
3. exchanges any two inputs that have the same shape, which must be noticed, or else the comparison proves nothing about them;
4. if cells differ, shows which steps of the model are also in the module, and where that ends.

Exit code: 0 the same, 1 different, 2 nothing was compared. What was not proven, although the cells are the same, stands under `open:` at the end.
"""

import argparse
import copy
import importlib.util
import inspect
import itertools
import linecache
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
from names import Name, Table, plain
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

# How far a cell can be off, as a part of the largest cell. This is rounding. It is no option on purpose: more than this is a mistake.
ROUNDING = {"f64": 1e-12, "f32": 1e-5, "f16": 4e-3, "bf16": 3e-2, "i64": 0, "i32": 0}
STORED = {"f64": "<f8", "f32": "<f4", "f16": "<f2", "bf16": "<f4", "i64": "<i8", "i32": "<i4"}
KINDS = {torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}
MOST_PAIRS = 15
MOST_STEPS = 12
PART = re.compile(r"@(\d+)$")
VALUE = re.compile(r"(\S+) : \{(.*?)\} (\w+)")


class Stop(Exception):
    """Nothing can be compared, and why."""


# ---- the module


def cells(t):
    """A copy for NumPy, which does not know bfloat16: those cells become f32."""
    t = t.detach().cpu().resolve_conj().resolve_neg()
    return (t.float() if t.dtype == torch.bfloat16 else t).numpy().copy()


def tensors(value, numbers=False):
    """The tensors in lists, tuples and dictionaries, each with the way there. With `numbers`, also those of Python."""
    for path, part in pytree.tree_flatten_with_path(value)[0]:
        if numbers and type(part) in (int, float):
            part = torch.tensor(part)
        if isinstance(part, torch.Tensor):
            yield [str(getattr(k, "idx", getattr(k, "key", getattr(k, "name", k)))) for k in path], part


def named(f, args, kwargs):
    """All tensors that the module can read: weights, buffers and arguments, with all names that each has."""
    given = []
    if isinstance(f, torch.nn.Module):
        given += [*f.named_parameters(remove_duplicate=False), *f.named_buffers(remove_duplicate=False)]
    call = f.forward if isinstance(f, torch.nn.Module) else f
    try:
        bound = inspect.signature(call).bind(*args, **kwargs)
    except ValueError:
        raise Stop(f"{f} does not say what its arguments are called. Write a function that calls it") from None
    for name, value in bound.arguments.items():
        many = bound.signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD
        given += [(plain(".".join(path if many else [name, *path])), t) for path, t in tensors(value, numbers=True)]
    own = {}
    for name, t in given:
        own.setdefault(id(t), ([], t))[0].append(name)
    return list(own.values())


def no_constants(given):
    """Weights that begin as all 0 or all 1 hide mistakes: a factor that is left out would not show. They get random numbers."""
    changed = []
    for own, t in given:
        if isinstance(t, torch.nn.Parameter) and t.is_floating_point() and t.numel() and bool((t == t.flatten()[0]).all()):
            with torch.no_grad():
                t.add_(torch.randn_like(t) * 0.5)
            changed.append(own[0])
    return changed


class Steps(TorchDispatchMode):
    """What the module computes, one tensor after the other, with the line of Python that did it."""

    SKIP = (os.path.dirname(torch.__file__), os.path.abspath(__file__))

    def __init__(self):
        super().__init__()
        self.all = []
        self.ties = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        frame = sys._getframe(1)
        while frame and os.path.abspath(frame.f_code.co_filename).startswith(self.SKIP):
            frame = frame.f_back
        where = (frame.f_code.co_filename, frame.f_lineno) if frame else ("?", 0)
        if func is torch.ops.aten.topk.default:
            self.ties += self.at_the_edge(*args, **(kwargs or {}))
        self.all += [(where, func.overloadpacket.__name__, cells(t)) for _, t in tensors(out)]
        return out

    @staticmethod
    def at_the_edge(x, k, dim=-1, largest=True, sorted=True):
        """In how many rows the last chosen cell is as large as the first that was left out."""
        if k == 0 or k >= x.shape[dim]:
            return 0
        v = x.sort(dim, descending=largest).values
        a, b = v.select(dim, k - 1), v.select(dim, k)
        return int(((a == b) & a.isfinite()).sum())


def smaller(f, args, kwargs):
    """The module with small arguments, or with small weights if no argument has fractions."""
    less = lambda x: x * 1e-3 if isinstance(x, torch.Tensor) and x.is_floating_point() else x
    if any(t.is_floating_point() for _, t in tensors((args, kwargs))):
        return f, pytree.tree_map(less, args), pytree.tree_map(less, kwargs)
    if isinstance(f, torch.nn.Module):
        for w in f.parameters():
            if w.is_floating_point():
                w.mul_(1e-3)
    return f, args, kwargs


class Run:
    """One run of the module: what it was given, and what came out."""

    def __init__(self, example, seed, small=False):
        torch.manual_seed(seed)
        with torch.no_grad():
            made = example()
            if isinstance(made, tuple) and len(made) == 2 and isinstance(made[1], torch.Tensor):
                made = made[0], (made[1],)
            if not isinstance(made, tuple) or len(made) not in (2, 3) or not isinstance(made[1], tuple):
                raise Stop("example() must return (module, (arguments, …)), or (module, (arguments, …), {'name': argument})")
            f, args, kwargs = (*made, {})[:3]
            self.changed = no_constants(named(f, args, kwargs))
            if small:
                f, args, kwargs = smaller(f, args, kwargs)
        given = named(f, args, kwargs)
        # copied before the run, because the module may write into them
        self.given = [(own, cells(t)) for own, t in given]
        self.fresh = copy.deepcopy((f, args, kwargs))
        again = copy.deepcopy(self.fresh)
        torch.manual_seed(seed + 1)
        with torch.no_grad():
            other = [cells(t) for _, t in tensors(again[0](*again[1], **again[2]))]
        self.steps = Steps()
        torch.manual_seed(seed)
        before = torch.get_rng_state()
        with torch.no_grad(), self.steps:
            out = f(*args, **kwargs)
        drawn = not torch.equal(before, torch.get_rng_state())
        found = [(".".join(["result", *path]), t) for path, t in tensors(out)]
        if drawn or len(found) != len(other) or any(not np.array_equal(cells(a), b, equal_nan=True) for (_, a), b in zip(found, other)):
            raise Stop(
                "the module draws random numbers, or gives other results each time for the same inputs. A model has no random numbers.\n"
                "If it is dropout, call .eval() in example(). If not, say which line it is, and do not translate it"
            )
        # what it wrote in place, such as a cache, is a result too
        for (own, old), (_, t) in zip(self.given, given, strict=True):
            if not np.array_equal(old, cells(t), equal_nan=True):
                found.append((f"{own[0]}, which the module changes in place", t))
        had = {n for own, _ in given for n in own}
        same = {id(t) for _, t in given}
        for own, t in named(f, args, kwargs):
            if id(t) not in same and (
                own[0] not in had or not np.array_equal(cells(t), next(x for o, x in self.given if own[0] in o), equal_nan=True)
            ):
                found.append((f"{own[0]}, which the module makes or replaces", t))
        if not found:
            raise Stop("the module returns no tensor")
        self.results = [(n, cells(t)) for n, t in found]
        self.kinds = [KINDS.get(t.dtype, "whole numbers") for _, t in found]
        plain_ones = (torch.Tensor, bool, str, type(None))
        self.unseen = [
            f"an argument of the type {type(x).__name__}"
            for x in pytree.tree_leaves((args, kwargs))
            if not isinstance(x, (*plain_ones, int, float))
        ]
        self.unseen += [f"a result of the type {type(x).__name__}" for x in pytree.tree_leaves(out) if not isinstance(x, plain_ones)]

    def own_rounding(self, k):
        """How far result k of the module is from the same module in float64, as a part of the largest cell."""
        wide = lambda x: x.double() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
        f, args, kwargs = copy.deepcopy(self.fresh)
        try:
            with torch.no_grad():
                f = f.double() if isinstance(f, torch.nn.Module) else f
                out = [cells(t) for _, t in tensors(f(*pytree.tree_map(wide, args), **pytree.tree_map(wide, kwargs)))]
            d, big = off(self.results[k][1], out[k])
        except RuntimeError, TypeError, IndexError:
            return 0
        return d / big if big else 0


# ---- the model


class Model:
    """The model file, compiled for one device."""

    def __init__(self, a, folder):
        self.command, self.programs, self.folder, self.count = a.moonlet, a.device_program, folder, itertools.count()
        file = Path(a.model)
        shutil.copy(file, folder / "model.logical.moonlet")
        self.open = []
        self.function = a.function or self.only_function(file.read_text())
        (folder / "one.topo.moonlet").write_text("level chip device\nlevel node = chip x 1  nvswitch bw=900\n")
        (folder / "one.place.moonlet").write_text(f"place {self.function} on G:\n")
        said = self.moonlet("compile", *(folder / f"{f}.moonlet" for f in ["model.logical", "one.topo", "one.place"]), "-o", folder / "one.system.moonlet")
        print(said.replace(f"{folder}/", ""), end="")
        self.text = (folder / "one.system.moonlet").read_text()
        # `along`: the axis of which `repeat` reads one entry in each round, and its number in the input, if there is one such axis
        self.inputs, self.along, self.steps, self.shape = {}, {}, [], {}
        for line in self.text.splitlines():
            if m := re.fullmatch(r"  \w+:\S+: (\w+) (.*?) → (.*?)(?:  after\(.*\))?", line):
                made = [(v[1], self.axes(v[2]), v[3]) for v in VALUE.finditer(m[3])]
                self.shape |= {name: (axes, kind) for name, axes, kind in made}
                if m[1] == "load":
                    self.load(m[2].removesuffix(" ← ext"), *made[0][1:])
                else:
                    self.steps.append((f"{m[1]} {m[2]}", [name for name, _, _ in made]))
            elif line.startswith("  return "):
                self.returns = line.removeprefix("  return ").split(", ")
        self.parts = self.split(self.text)

    def load(self, source, axes, kind):
        """`load w[layer:4=0, h]` reads one entry of the input `w`. The value has the sizes of the other axes."""
        name, inside = re.fullmatch(r"([^\s\[]+)(?:\[(.*)\])?", source).groups()
        if inside is not None:
            sizes, file = dict(axes), [re.fullmatch(r"([^:]+)(?::(\d+)=\d+)?", a).groups() for a in inside.split(", ")]
            axes = [(a, size or sizes[a]) for a, size in file]
            if len(one := [k for k, (_, size) in enumerate(file) if size]) == 1:
                self.along[name] = (file[one[0]][0], one[0])
        self.inputs[name] = (axes, kind)

    def once(self, note):
        """Notes something that is not proven, for the `open:` lines at the end."""
        if note not in self.open:
            self.open.append(note)

    @staticmethod
    def only_function(text):
        """The function that no other one calls."""
        heads = re.findall(r"^(\w+)\(", text, re.MULTILINE)
        top = [h for h in heads if len(re.findall(rf"\b{h}\b(?=\(|(?:\(.*?\))? over )", text)) == 1]
        if len(top) != 1:
            raise Stop(f"say which function it is: --function {' or '.join(top or heads) or '<name>'}")
        return top[0]

    @staticmethod
    def axes(text):
        """Names and sizes. A size with `..` is an upper bound."""
        return [(n, s) for n, s in (part.split(":", 1) for part in text.split(", ") if part)]

    def moonlet(self, *args):
        try:
            r = subprocess.run([self.command, *map(str, args)], capture_output=True, encoding="utf-8")
        except FileNotFoundError:
            raise Stop(f"there is no command {self.command}. Give it with --moonlet <file>") from None
        if r.returncode:
            text = (r.stdout + r.stderr).replace(f"{self.folder}/", "")
            more = ""
            if "not implemented" in text:
                more = "\nThe names and axes are right, but nothing here computes that operation, so no values were compared. Say so in the report"
            raise Stop(f"moonlet {args[0]} says:\n{text.rstrip()}{more}")
        return r.stdout + r.stderr

    def split(self, text):
        k = next(self.count)
        (file := self.folder / f"s{k}.system.moonlet").write_text(text)
        self.moonlet("split", file, "-o", self.folder / f"parts{k}")
        return self.folder / f"parts{k}"

    def run(self, inputs, parts=None):
        k = next(self.count)
        (given := self.folder / f"in{k}").mkdir()
        for name, x in inputs.items():
            np.save(given / f"{name}.npy", x)
        out = self.folder / f"out{k}"
        programs = [x for p in self.programs for x in ("--device-program", p)]
        self.moonlet("run", parts or self.parts, "--inputs", given, "--results", out, *programs)
        return {f.name.removesuffix(".npy"): np.load(f) for f in out.glob("*.npy")}

    def everything(self, inputs):
        """All values that the model computes, and not only the results."""
        made = [n for _, names in self.steps for n in names]
        return self.run(inputs, self.split(re.sub(r"(?m)^  return .*$", "  return " + ", ".join(made), self.text)))


def shown(axes, kind):
    return "{" + ", ".join(f"{n}:{s}" for n, s in axes) + "} " + kind


def fits(shape, axes):
    return len(shape) == len(axes) and all(n <= int(s[2:]) if s.startswith("..") else n == int(s) for n, (_, s) in zip(shape, axes))


def stored(name, x, kind):
    if kind not in STORED:
        raise Stop(f"the input {name} is {kind}, which this script cannot write")
    if x.dtype.kind == "c":
        raise Stop(
            f"the input {name} is complex in the module. A model has no complex numbers: take the angle, or both parts as an axis of 2"
        )
    y = x.astype(STORED[kind], order="C")
    if x.dtype.kind in "iu" and not np.array_equal(x, y) or x.dtype.kind == "f" and kind.startswith("i"):
        raise Stop(f"the input {name} is {x.dtype} in the module, and {kind} in the model cannot hold it")
    kept = torch.from_numpy(y).bfloat16().float().numpy() if kind == "bf16" else y if kind == "f16" else None
    if kept is not None and not np.array_equal(x, kept, equal_nan=True):
        raise Stop(
            f"the input {name} is {kind} in the model, and the module has cells there that {kind} cannot hold. Compare with f32 in both"
        )
    return y


def apart(x, axes, sizes):
    """A tensor whose names say `heads·hd` for a dimension, with a dimension for each axis. As it is, if they do not fit."""
    names = [d.split("·") for d in axes]
    if len(names) != x.ndim or all(len(d) == 1 for d in names):
        return x, axes
    shape = [[int(n) if (n := str(sizes.get(a))).isdigit() else 0 for a in d] if len(d) > 1 else [size] for d, size in zip(names, x.shape)]
    if [math.prod(d) for d in shape] != list(x.shape):
        return x, axes
    return x.reshape(sum(shape, [])), sum(names, [])


def split(own, x, parts, axes):
    """A tensor that the model reads entry by entry, as `repeat` does. The axis of the entries is the one that a part does not have."""
    have = [n for n, _ in parts[0][1]]
    if axes is not None:
        x, axes = apart(x, axes, dict(parts[0][1]))
        ways = [k for k, n in enumerate(axes) if n not in have] if len(axes) == x.ndim else []
        rest = [n for n in axes if n in have]
    else:
        ways = [k for k in range(x.ndim) if x.shape[k] == len(parts) and fits(x.shape[:k] + x.shape[k + 1 :], parts[0][1])]
        rest = have
    if len(ways) != 1 or sorted(rest) != sorted(have):
        raise Stop(
            f'{own} is {list(x.shape)}, and the model reads it in {len(parts)} parts {shown(*parts[0][1:])}. Say the axes of the tensor in names: "{own}": "{re.sub(PART, "", parts[0][0])}[…]"'
        )
    x = np.moveaxis(x, ways[0], 0)
    if len(x) != len(parts):
        raise Stop(f"{own} has {len(x)} entries, and the model reads {len(parts)}")
    return {name: x[k].transpose([rest.index(n) for n in have]) for k, (name, _, _) in enumerate(parts)}


def assign(model, run, table):
    """The tensor of the module for each input of the model."""
    # a weight that `repeat` reads has a number for each round: p_w@0. Another input is one file for all rounds, and the module can have
    # a tensor for each
    parts = {}
    for name, (axes, kind) in model.inputs.items():
        if m := re.search(PART, name):
            parts.setdefault(name[: m.start()], {})[int(m[1])] = (name, axes, kind)
    found, whose, left, rounds = {}, {}, [], {}

    def give(name, own, x):
        if name in whose:
            raise Stop(f"{whose[name]} and {own} are both {name}")
        found[name], whose[name] = x, own

    def put(name, one, own, x):
        if one is None:
            give(name, own, x)
        elif one in rounds.setdefault(name, {}):
            raise Stop(f"{rounds[name][one][0]} and {own} are both entry {one} of {name}")
        else:
            rounds[name][one] = own, x

    for own, x in run.given:
        used = False
        for name, axes in list(dict.fromkeys(to for n in own if (to := table.of(n)))) or [Name(plain(n)) for n in own]:
            if name in parts:
                all_ = [parts[name][k] for k in sorted(parts[name])]
                for part, y in split(own[0], x, all_, axes).items():
                    give(part, own[0], y)
                used = True
            m = re.search(PART, name)
            one = None
            if m and name not in model.inputs and (stack := name[: m.start()]) in model.along:
                name, one = stack, int(m[1])
            if name not in model.inputs:
                continue
            used = True
            have, kind = model.inputs[name]
            if one is not None:
                have = [a for k, a in enumerate(have) if k != model.along[name][1]]
            want, y = [n for n, _ in have], x
            if axes is not None:
                y, axes = apart(x, axes, dict(have))
            if axes is None:
                put(name, one, own[0], x)
            elif sorted(axes) != sorted(want) or len(axes) != y.ndim:
                raise Stop(
                    f"names: {own[0]} has the shape {list(x.shape)} and the axes [{', '.join(axes)}], and {name} of the model is {shown(have, kind)}"
                )
            else:
                put(name, one, own[0], y.transpose([axes.index(n) for n in want]))
        if not used:
            left.append((own[0], x.shape))
    for name, each in rounds.items():
        (axis, at), (have, _) = model.along[name], model.inputs[name]
        if (n := int(have[at][1])) != len(each) or max(each) >= n:
            raise Stop(f"{name} has {n} entries of {axis}, and the module has tensors for {', '.join(map(str, sorted(each)))}")
        for own, x in each.values():
            if not fits(x.shape, rest := [a for k, a in enumerate(have) if k != at]):
                raise Stop(f"{own} is {list(x.shape)} in the module, and an entry of {name} is {shown(rest, model.inputs[name][1])} in the model")
        give(name, ", ".join(own for own, _ in each.values()), np.stack([each[k][1] for k in range(n)], at))
    missing = [f"  {n} : {shown(*s)}" for n, s in model.inputs.items() if n not in found]
    if missing:
        free = [f"  {n}  {list(s)}" for n, s in left]
        raise Stop(
            "\n".join(
                [
                    "these inputs of the model have no tensor:",
                    *missing,
                    "these tensors of the module have no input:",
                    *(free or ["  none"]),
                    "`names` in the example file says which is which",
                ]
            )
        )
    for n, x in found.items():
        if not fits(x.shape, model.inputs[n][0]):
            raise Stop(
                f'{whose[n]} is {list(x.shape)} in the module, and {n} is {shown(*model.inputs[n])} in the model. If only the order differs, change it in the model, or give the axes of the tensor: "{whose[n]}": "{n}[…]"'
            )
    return {n: stored(n, x, model.inputs[n][1]) for n, x in found.items()}, left


def ordered(model, name, x, want, orders, k):
    """A result with its axes in the order of the module."""
    have = [n for n, _ in model.shape[name][0]]
    if k < len(orders):
        order = [n.strip() for n in orders[k].split(",") if n.strip()]
        if sorted(order) != sorted(have):
            raise Stop(f"results: {orders[k]!r} has other axes than {name} : {shown(*model.shape[name])}")
        return x.transpose([have.index(n) for n in order])
    if x.shape == want.shape:
        return x
    ways = [p for p in itertools.permutations(range(x.ndim)) if x.transpose(p).shape == want.shape] if x.ndim == want.ndim <= 6 else []
    if len(ways) == 1:
        theirs = ", ".join(have[k] for k in ways[0])
        note = f"{name} has the axes in the order {', '.join(have)}, and the module returns {theirs}. The cells are compared, but whoever reads the result gets another shape. For that of the module, write -> {{{theirs}}} in the head of the function"
        model.once(note)
        return x.transpose(ways[0])
    if ways:
        raise Stop(
            f'{name} is {shown(*model.shape[name])}, and the module has the shape {list(want.shape)}. Say which axis is which: results = ["{", ".join(have)}"], one text for each result'
        )
    raise Stop(f"{name} is {shown(*model.shape[name])}, and the module returns the shape {list(want.shape)}")


def off(got, want):
    """The largest difference, and the largest cell. Cells that are infinite or NaN have to be the same."""
    a, b = got.astype(np.float64), want.astype(np.float64)
    odd = ~np.isfinite(b)
    if not np.array_equal(a[odd], b[odd], equal_nan=True) or not np.isfinite(a[~odd]).all():
        return np.inf, np.abs(b[~odd]).max(initial=0)
    a, b = a[~odd], b[~odd]
    while (big := np.abs(b).max(initial=0)) > 1e4:
        # a mask often fills in -1e9 or the like. That is no measure for the other cells
        rest = np.abs(b) < big
        if big <= 1e4 * np.abs(b[rest]).max(initial=0) or not b[rest].any():
            break
        if np.abs(a[~rest] - b[~rest]).max() > 1e-5 * big:
            return np.inf, big
        a, b = a[rest], b[rest]
    return np.abs(a - b).max(initial=0), big


def compare(model, run, got, orders):
    """One line of text for each result, and whether they are the same."""
    if len(got) < len(model.returns):
        raise Stop(f"moonlet run wrote {', '.join(got)}, and not {', '.join(model.returns)}")
    if len(model.returns) > len(run.results):
        raise Stop(
            f"the model returns {', '.join(model.returns)}, and the module has only {len(run.results)}: {', '.join(n for n, _ in run.results)}"
        )
    lines, same = [], True
    for k, (name, (whose, want)) in enumerate(zip(model.returns, run.results)):
        if want.dtype.kind == "c":
            raise Stop(f"{whose} is complex. Let the module return torch.view_as_real of it, and the model both parts")
        d, big = off(ordered(model, name, got[name], want, orders, k), want)
        kind, more = model.shape[name][1], ""
        its = run.kinds[k]
        if (
            kind not in ROUNDING
            or (its == "whole numbers") != kind.startswith("i")
            or ROUNDING[kind] > max(ROUNDING.get(its, 0), ROUNDING["f32"])
        ):
            raise Stop(
                f"{whose} is {its} in the module, and {name} is {kind} in the model, so the cells cannot be compared as exactly as the module has them"
            )
        allowed = max(ROUNDING[kind], ROUNDING.get(its, 0))
        if allowed > 1e-3:
            model.once(f"{name} is {its}, whose cells are so rough that a similar formula can pass. Compare also with f32 in both")
        ok = d <= allowed * big
        if not ok and kind == "f32" and d <= 1e-3 * big and (own := run.own_rounding(k)) > 0:
            # a module that rounds a lot cannot be met more exactly than it meets itself
            ok, more = d <= 4 * own * big, f" (the module in float64 is {own * big:.1e} away from itself)"
            if ok:
                model.once(f"{name} is only as exact as the module itself, which rounds a lot here. A mistake of that size would not show")
        same &= ok
        lines.append(f"{name} = {whose}: {'the same' if ok else 'DIFFERENT'}, largest difference {d:.1e}, largest cell {big:.3g}{more}")
    return lines, same


# ---- where it begins to differ


def partner(x, steps, by_size):
    """The first tensor of the module with the same cells, in whatever order they stand: a model knows an axis by its name, not by its place."""
    if x.size < 2 or x.dtype.kind not in "fiu":
        return None
    a = np.sort(x.astype(np.float64), axis=None)
    if a[0] == a[-1]:
        return None
    for k in by_size.get(x.size, []):
        b = steps[k][3]
        with np.errstate(invalid="ignore"):
            if np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(
                a, b, rtol=0, atol=2e-6 * np.abs(b[np.isfinite(b)]).max(initial=0), equal_nan=True
            ):
                return k
    return None


def reads(text):
    """The values that a step of the model reads."""
    return re.findall(r"([^\s,\[]+)\[", text)


def trace(model, run, inputs):
    """The steps of the model, each with the line of the module that has the same cells, and the first step after which none has."""
    values = model.everything(inputs)
    steps = [(where, op, x, np.sort(x.astype(np.float64), axis=None)) for where, op, x in run.steps.all if x.dtype.kind in "fiu"]
    by_size = {}
    for k, s in enumerate(steps):
        by_size.setdefault(s[2].size, []).append(k)
    rows = [(text, name, partner(values[name], steps, by_size)) for text, names in model.steps for name in names]
    known = {name for _, name, at in rows if at is not None}
    # a value is behind the mistake if nothing that is made of it is in the module
    leads = set(known)
    for text, name, _ in reversed(rows):
        if name in leads:
            leads.update(reads(text))
    # steps that read only whole numbers are no mistake: they can make a mask, which the module may have ready
    given = known | {n for n, (_, kind) in model.inputs.items() if not kind.startswith("i")}
    first = next(
        (k for k, (text, name, _) in enumerate(rows) if name not in leads and not text.startswith("rename ") and given & set(reads(text))),
        None,
    )

    def line(k):
        file, number = steps[k][0]
        if not number:
            return f"{steps[k][1]}, in a module of PyTorch"
        return f"{os.path.basename(file)}:{number}: {linecache.getline(file, number).strip()}"

    if run.steps.ties:
        print(
            "\nLook at this first: a topk of the module had equal cells at the edge of what it chose. A model takes the first of them, and PyTorch may take another one."
        )
    print("\nSteps of the model, each with the line of the module that has the same cells, in any order:")
    end = len(rows) if first is None else first + 1
    paired = [k for k in range(end) if rows[k][2] is not None]
    if not paired:
        print("  none")
    if len(paired) > MOST_STEPS:
        print(f"  … {len(paired) - MOST_STEPS} steps before")
    for k in paired[-MOST_STEPS:]:
        print(f"  {rows[k][1]} = {rows[k][0]}\n      {line(rows[k][2])}")
    if first is None:
        print("Nothing else is wrong but the last step, or what is returned.")
    else:
        print(f"The first step after which nothing is the same:\n  {rows[first][1]} = {rows[first][0]}")
        print("Look at it, and at each pair above: if the model's k is a line about v, those two are exchanged.")
        print("This is a hint. A right step has no partner either if the module computes in another order.")
    for n, (axes, kind) in [*model.inputs.items(), *((r, model.shape[r]) for r in model.returns)]:
        if len({size for _, size in axes}) < len(axes):
            print(
                f"{n} : {shown(axes, kind)} has two axes of the same size. If the module has them in another order, no shape shows it: {'results' if n in model.returns else 'names'} can say the order."
            )


# ---- all together


def exchanges(model, run, inputs, orders):
    """Exchanges inputs of the same shape, and the entries of one that `repeat` reads one by one. If nobody notices, the comparison says nothing about
    which is which."""
    alike, places = {}, {}
    for name, x in inputs.items():
        if name in model.along:
            axis, at = model.along[name]
            places |= {f"{name}[{axis}={k}]": (name, (slice(None),) * at + (k,)) for k in range(x.shape[at])}
        else:
            places[name] = (name, ...)
    for place, (name, at) in places.items():
        if (x := inputs[name][at]).size > 1:
            alike.setdefault((x.shape, x.dtype.str), []).append(place)

    def exchanged(a, b):
        (of_a, at_a), (of_b, at_b) = places[a], places[b]
        new = inputs | {name: inputs[name].copy() for name in {of_a, of_b}}
        new[of_a][at_a], new[of_b][at_b] = inputs[of_b][at_b], inputs[of_a][at_a]
        return new

    pairs = [p for names in alike.values() for p in itertools.combinations(names, 2)]
    if len(pairs) > MOST_PAIRS:
        print(f"  only {MOST_PAIRS} of {len(pairs)} pairs of the same shape are exchanged")
        step = len(pairs) / MOST_PAIRS
        pairs = [pairs[int(k * step)] for k in range(MOST_PAIRS)]
    for a, b in pairs:
        if np.array_equal(*(inputs[name][at] for name, at in (places[a], places[b])), equal_nan=True):
            model.once(f"{a} and {b} have the same numbers, so nothing shows which is which. Let example() give each its own")
            continue
        try:
            _, same = compare(model, run, model.run(exchanged(a, b)), orders)
        except Stop:
            same = False  # refused, for example because a number is no row of the other table
        print(f"  {a} and {b} exchanged: {'NOT NOTICED' if same else 'noticed'}")
        if same:
            model.once(
                f"{a} and {b} can be exchanged without a difference. If the module treats both alike, say so. If not, give other inputs"
            )
    if not pairs:
        print("  no two inputs have the same shape, so none can be exchanged")


def load(path):
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec = importlib.util.spec_from_file_location("the_example", path)
    if spec is None:
        raise Stop(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules["the_example"] = module
    spec.loader.exec_module(module)
    return module


def check(a, folder):
    given = load(a.example_file)
    example = getattr(given, a.example, None)
    if example is None:
        raise Stop(f"{a.example_file} has no function {a.example}")
    try:
        table = Table(getattr(given, "names", {}))
    except ValueError as e:
        raise Stop(e) from None
    orders = getattr(given, "results", [])
    model = Model(a, folder)
    before = None
    # the second time with small numbers
    for k, (seed, small) in enumerate([(a.seeds[0], False), (a.seeds[0], True), *((s, False) for s in a.seeds[1:])]):
        run = Run(example, seed, small)
        inputs, left = assign(model, run, table)
        if wrong := table.without([n for own, _ in run.given for n in own]):
            raise Stop(f"names: {wrong[0]!r} is no weight, buffer or argument of the module")
        if k == 0:
            for n in run.changed:
                print(f"note: all cells of the weight {n} were the same. It got random numbers, so that a mistake can show")
            for n, s in left:
                print(f"note: the model does not read {n} {list(s)}. Is that right?")
            for n, x in inputs.items():
                if x.size > 1 and (x == x.flat[0]).all():
                    model.once(f"all cells of {n} are the same, which hides mistakes. Let example() give it random numbers")
            for n in [n for n, _ in run.results[len(model.returns) :]] + run.unseen:
                model.once(f"not compared: {n}")
        elif not small:
            if all(np.array_equal(x, before[n], equal_nan=True) for n, x in inputs.items()):
                model.once("example() gives the same numbers for another seed. Leave torch.manual_seed to this script")
        if not small:
            before = inputs
        lines, same = compare(model, run, model.run(inputs), orders)
        for text in lines:
            print(f"seed {seed}{', small numbers' if small else ''}: {text}")
        if not same:
            if small:
                print("\nOnly small numbers show it. That is most often an eps: another number, or outside of the root instead of inside")
            trace(model, run, inputs)
            return 1
        if k == 0:
            shown_ = [(n, x[np.isfinite(x)]) for n, x in run.results[: len(model.returns)] if x.size > 1]
            empty = [n for n, x in shown_ if not x.size or x.min() == x.max()]
            if empty and len(empty) == len(model.returns):
                raise Stop("all cells of the results are the same, or none is a number. That proves nothing: give other inputs")
            for n in empty:
                model.once(f"all cells of {n} are the same, or none is a number, which proves little")
            exchanges(model, run, inputs, orders)
    seeds = f"{len(a.seeds)} seeds" if len(a.seeds) > 1 else "one seed"
    print(f"the same as the module, for {seeds}" + (", but open:" if model.open else ""))
    for n in model.open:
        print(f"  open: {n}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("example_file")
    p.add_argument("model")
    p.add_argument("--function", help="the function of the model. Needed if there are several that no other one calls")
    p.add_argument("--example", default="example", help="the function in example.py")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--moonlet", default=os.environ.get("MOONLET", "moonlet"))
    p.add_argument(
        "--device-program", action="append", default=[], metavar="chip=<file>", help="as in moonlet run, for operations of your own"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="moonlet-check-") as folder:
        try:
            return check(a, Path(folder).resolve())
        except Stop as e:
            print(f"not compared: {e}")
            return 2
        except Exception:
            traceback.print_exc()
            print("not compared: the module, or this script, stopped with the error above")
            return 2


if __name__ == "__main__":
    sys.exit(main())
