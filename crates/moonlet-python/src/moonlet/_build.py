"""Evaluating the source of a model. Tensors have only axes here, and nothing is computed but settings."""

import ast
import builtins
import dataclasses
import enum
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import FunctionType, ModuleType
from typing import Any

from . import _native, ops
from ._check import Model
from ._problem import ModelError, Place, Problem, near
from ._read import Class, Def, Group, Layers, Param, Reader, Reported, Shape, Type, is_text, names_of
from ._source import File
from ._text import Axis, Call, Function, Mark, Page, Renamed, Text, join, key
from .weights import Params

MAX_CALLS = 48
MAX_LINES = 200_000
OPERATIONS = frozenset(name for name, *_ in _native.operations())
"""What is called by name in the text. No function can have such a name there."""

# ---------------- values ----------------


@dataclass(frozen=True)
class Setting:
    """Known now: a number, a text, a configuration, a function."""

    value: Any


@dataclass(frozen=True)
class Tensor:
    axes: tuple[Axis, ...]


@dataclass(frozen=True)
class Weights:
    cls: Class
    axes: tuple[Axis, ...]
    """For each axis of the class."""
    more: tuple[Axis, ...]
    """Axes that every tensor in it has besides, after a take with a tensor."""
    path: str
    """Where it is in the inputs of the model."""


@dataclass(frozen=True)
class Stacked:
    axis: Axis
    group: Weights
    part: tuple[int, int] | None = None
    """From and to, without the last. Only between `for … in` and `:`."""


@dataclass(frozen=True)
class Several:
    """The results of a function."""

    values: tuple[Tensor | Unknown, ...]


@dataclass(frozen=True)
class Unknown:
    """Came from a mistake that is in the list."""


type Value = Setting | Tensor | Weights | Stacked | Several | Unknown
UNKNOWN = Unknown()


@dataclass(frozen=True)
class Expr:
    value: Value
    text: Text = ()
    kind: str = ""
    """`+`, `*` or `*[`, if that is the outermost operator."""

    def inside(self, *kinds: str) -> Text:
        return self.text if self.kind in ("", *kinds) else ("(", *self.text, ")")


NOTHING = Expr(UNKNOWN)


@dataclass(eq=False)
class Frame:
    """A function that is being evaluated."""

    d: Def
    axes: dict[str, Axis | None]
    """`None`: nothing has made this axis yet."""
    values: dict[str, Value]
    calls: tuple[tuple[str, Place | None], ...]
    around: set[Axis]
    """The axes of everything that came in."""
    above: Frame | None = None
    lines: list[Text] = field(default_factory=list)
    results: tuple[Value, ...] | None = None


BUILTINS = (abs, all, any, bool, enumerate, float, int, len, list, max, min, range, reversed, round, sum, tuple, zip)
BINARY: dict[type[ast.operator], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.MatMult: operator.matmul,
}
UNARY: dict[type[ast.unaryop], Callable[..., Any]] = {
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}
COMPARE: dict[type[ast.cmpop], Callable[..., Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def fixed(v: Any) -> bool:
    """Can this never change? Only then may a function use it from outside without getting it as an argument."""
    if v is None or isinstance(v, (int, float, str, bytes, enum.Enum, range, ModuleType, FunctionType)) or any(v is b for b in BUILTINS):
        return True
    if isinstance(v, type):
        return issubclass(v, (enum.Enum, Params))
    if isinstance(v, (tuple, frozenset)):
        return all(map(fixed, v))
    if dataclasses.is_dataclass(v) and type(v).__dataclass_params__.frozen:
        return all(fixed(getattr(v, f.name)) for f in dataclasses.fields(v))
    return False


def huge(op: ast.operator, a: Any, b: Any) -> bool:
    """Would this take all of the memory?"""
    match op:
        case ast.Pow() | ast.LShift():
            return isinstance(a, int) and isinstance(b, int) and a.bit_length() * b > 1 << 16
        case ast.Mult():
            return any(
                isinstance(x, (str, bytes, list, tuple)) and isinstance(n, int) and len(x) * n > 1 << 20 for x, n in ((a, b), (b, a))
            )
    return False


def shape(axes: tuple[Axis, ...]) -> str:
    return "{" + ", ".join(a.name for a in axes) + "}"


def what(v: Value) -> str:
    match v:
        case Tensor():
            return "a tensor " + shape(v.axes)
        case Weights():
            return f"the weights {v.cls.name}"
        case Stacked():
            return f"a stack of {v.group.cls.name}, one for each {v.axis.name}"
        case Several():
            return f"{len(v.values)} values"
        case Setting():
            s = repr(v.value)
            return s if len(s) < 40 else f"a {type(v.value).__name__}"
    return "unknown"


# ---------------- evaluating ----------------


class Builder:
    def __init__(self) -> None:
        self.problems: list[Problem] = []
        self.calls: tuple[tuple[str, Place | None], ...] = ()
        self.reader = Reader(self.report)
        self.made: dict[str, Axis] = {}
        """Axes that came from rename and top_k."""
        self.given: dict[str, Axis] = {}
        """Axes of the inputs of the model."""
        self.functions: dict[tuple, Function] = {}
        self.taken: set[str] = set()
        self.read: dict[str, dict[str, set[str]]] = {}
        """Which weights with `| None` were read: class, path, names."""
        self.groups: dict[Class, tuple[str, dict[str, Axis], list[Text]]] = {}
        self.places: dict[str, Class] = {}
        """The class of every group in the inputs, by path."""
        self.name = ""
        self.work = 0

    def report(self, file: File, node: ast.AST, message: str, *help: str) -> None:
        p = Problem(message, file.place(node), help, self.calls)
        self.reader.count += 1
        if p not in self.problems:
            self.problems.append(p)

    def wrong(self, f: Frame, node: ast.AST, message: str, *help: str) -> Expr:
        self.report(f.d.file, node, message, *help)
        return NOTHING

    def unique(self, name: str) -> str:
        # an operation is still called by its own name
        base = name + "_" if name in OPERATIONS else name
        name, n = base, 2
        while name in self.taken:
            name, n = f"{base}_{n}", n + 1
        self.taken.add(name)
        return name

    # ---------------- names ----------------

    def find(self, f: Frame, node: ast.Name) -> Value:
        name = node.id
        if name in f.d.locals:
            if name in f.values:
                return f.values[name]
            help = f"{name} is assigned somewhere in {f.d.node.name}, so in Python it is a local name in all of the function"
            return self.wrong(f, node, f"{name} has no value here", help).value
        if name in f.axes:
            return self.wrong(
                f, node, f"{name} is an axis, not a value", "axes go where an operation asks for one: over=, axis=, to="
            ).value
        for place in (f.d.names, f.d.fn.__globals__, vars(builtins)):
            if name in place:
                return self.outside(f, node, name, place[name])
        all = [*f.values, *f.axes, *f.d.names, *f.d.fn.__globals__]
        return self.wrong(f, node, f"there is no {name}", *near(name, all)).value

    def outside(self, f: Frame, node: ast.AST, name: str, v: Any) -> Value:
        if fixed(v) or type(v).__name__ == "builtin_function_or_method" or isinstance(v, type):
            return Setting(v)
        if type(v).__name__ == "TypeVar":
            return self.wrong(f, node, f"{name} is an axis of another function", f"add it to the brackets after {f.d.node.name}").value
        return self.wrong(
            f,
            node,
            f"{name} comes from outside of {f.d.node.name} and can change: it is a {type(v).__name__}",
            "pass it as an argument, or make it a frozen dataclass or a tuple",
        ).value

    def axis(self, f: Frame, node: ast.expr) -> Axis:
        """An axis that exists."""
        if not isinstance(node, ast.Name):
            self.wrong(f, node, "an axis is needed here", "axes are the names in brackets after the name of the function")
            raise Reported
        if node.id not in f.axes:
            self.wrong(
                f,
                node,
                f"there is no axis {node.id} in {f.d.node.name}",
                *(near(node.id, f.axes) or (f"axes stand in brackets: def {f.d.node.name}[{', '.join([*f.axes, node.id])}](…)",)),
            )
            raise Reported
        a = f.axes[node.id]
        if a is None:
            self.wrong(
                f,
                node,
                f"the axis {node.id} is in no input of {f.d.node.name}, and nothing has made it yet",
                "rename(…, to=…) and top_k(…, to=…) make axes",
            )
            raise Reported
        return a

    def new_axis(self, f: Frame, node: ast.expr, size: int | None) -> Axis:
        """The axis that a value gets, which is a new one if this function has not made it yet."""
        if isinstance(node, ast.Name) and node.id in f.axes and f.axes[node.id] is None:
            base, name, n = node.id, node.id, 2
            here = {a.name for a in f.around} | {a.name for a in f.axes.values() if a}
            while name in here or name in self.given or (name in self.made and self.made[name].size != size):
                name, n = f"{base}_{n}", n + 1
            f.axes[base] = self.made.setdefault(name, Axis(name, size))
        return self.axis(f, node)

    # ---------------- expressions ----------------

    def eval(self, f: Frame, node: ast.expr) -> Expr:
        """Problems are reported, and give an unknown value."""
        try:
            e = self.apply(f, node)
        except Reported:
            return NOTHING
        return Expr(e.value, (Mark(f.d.file, node, e.text),), e.kind)

    def setting(self, f: Frame, node: ast.expr, why: str) -> Any:
        v = self.eval(f, node).value
        if isinstance(v, Setting):
            return v.value
        if v is not UNKNOWN:
            self.wrong(
                f,
                node,
                f"{why} has to be known when the text is written, but this is {what(v)}",
                "it can depend on settings, but not on tensors or weights",
            )
        raise Reported

    def compute(self, f: Frame, node: ast.AST, do: Any, *args: Any) -> Expr:
        try:
            return Expr(Setting(do(*args)))
        except Exception as e:  # noqa: BLE001 (what a setting raises is the mistake of the user)
            return self.wrong(f, node, f"{type(e).__name__}: {e}")

    def tensor(self, f: Frame, node: ast.expr) -> tuple[Tensor, Expr]:
        e = self.eval(f, node)
        match e.value:
            case Tensor():
                return e.value, e
            case Setting(value=v) if isinstance(v, (int, float)):
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}", "a formula cannot have constants yet")
            case Setting():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}")
            case Weights():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}", f"it has {', '.join(e.value.cls.weights)}")
            case Several() | Stacked():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}")
        raise Reported

    def two(self, f: Frame, a: ast.expr, b: ast.expr) -> tuple[Tensor, Expr, Tensor, Expr]:
        """Both, so that mistakes in both are found."""
        all = []
        for n in (a, b):
            try:
                all.append(self.tensor(f, n))
            except Reported:
                pass
        if len(all) < 2:
            raise Reported
        return *all[0], *all[1]

    def has(self, f: Frame, node: ast.expr, v: Tensor, side: str) -> Axis:
        a = self.axis(f, node)
        if a not in v.axes:
            self.wrong(f, node, f"there is no axis {a.name} in {side} {shape(v.axes)}")
            raise Reported
        return a

    def choose(self, f: Frame, node: ast.expr) -> ast.expr:
        """Follows `a if setting else b`."""
        while isinstance(node, ast.IfExp):
            node = node.body if self.setting(f, node.test, "a condition") else node.orelse
        return node

    def apply(self, f: Frame, node: ast.expr) -> Expr:
        self.spend(f, node)
        match node:
            case ast.Constant(value=v):
                return Expr(Setting(v))
            case ast.Name():
                return Expr(self.find(f, node), (node.id,))
            case ast.IfExp():
                return self.eval(f, self.choose(f, node))
            case ast.Attribute():
                return self.attribute(f, node)
            case ast.Subscript():
                return self.subscript(f, node)
            case ast.Call():
                return self.call(f, node)
            case ast.BinOp():
                return self.binary(f, node)
            case ast.Tuple(elts=all) | ast.List(elts=all):
                values = [self.setting(f, n, "a value in a tuple or list") for n in all]
                return Expr(Setting(tuple(values) if isinstance(node, ast.Tuple) else values))
            case ast.UnaryOp(op=op, operand=x):
                if isinstance(op, ast.USub) and isinstance(self.eval(f, x).value, Tensor):
                    return self.wrong(f, node, "there is no subtraction yet")
                return self.compute(f, node, UNARY[type(op)], self.setting(f, x, "a condition" if isinstance(op, ast.Not) else "a number"))
            case ast.BoolOp(op=op, values=all):
                known: Any = None
                for n in all:
                    known = self.setting(f, n, "a condition")
                    if bool(known) != isinstance(op, ast.And):
                        break
                return Expr(Setting(known))
            case ast.Compare(left=left, ops=signs, comparators=all):
                a, e = self.setting(f, left, "a condition"), NOTHING
                for sign, n in zip(signs, all, strict=True):
                    b = self.setting(f, n, "a condition")
                    e = self.compute(f, node, COMPARE[type(sign)], a, b)
                    if not isinstance(e.value, Setting) or not e.value.value:
                        return e
                    a = b
                return e
        return self.wrong(f, node, "this cannot be used here")

    def spend(self, f: Frame, node: ast.AST) -> None:
        self.work += 1
        if self.work > MAX_LINES * 5:
            self.wrong(f, node, "this model is too large", "look for loops in loops, and for calls that multiply")
            raise ModelError(self.problems)

    def attribute(self, f: Frame, node: ast.Attribute) -> Expr:
        e, name = self.eval(f, node.value), node.attr
        match e.value:
            case Weights() as g:
                w = g.cls.weights.get(name)
                if w is None:
                    if self.problems and not g.cls.weights:
                        return NOTHING
                    return self.wrong(
                        f,
                        node,
                        f"{ast.unparse(node.value)} has no weight {name}. It has {', '.join(g.cls.weights)}",
                        *near(name, g.cls.weights),
                    )
                if w.optional:
                    self.read.setdefault(g.path, {}).setdefault(g.cls.name, set()).add(name)
                v = self.make(w.type, dict(zip(g.cls.axes, g.axes, strict=True)), g.more, f"{g.path}.{name}")
                return Expr(v, (*e.text, ".", name))
            case Stacked() as s:
                return self.wrong(f, node, f"this is {what(s)}, so it has no {name}", "select one with [number], or write for … in …:")
            case Tensor() as t:
                return self.wrong(f, node, f"{what(t)} has no {name}", "operations are functions: softmax(x, over=…)")
            case Several() as s:
                return self.wrong(f, node, f"this is {what(s)}", "give each a name first: a, b = …")
            case Setting(value=v):
                r = self.compute(f, node, getattr, v, name)
                if isinstance(v, ModuleType) and isinstance(r.value, Setting):
                    return Expr(self.outside(f, node, f"{v.__name__}.{name}", r.value.value))
                return r
        return NOTHING

    def make(self, t: Type, axes: Mapping[str, Axis | None], more: tuple[Axis, ...], path: str) -> Tensor | Weights | Stacked:
        """The value that a type describes."""

        def get(names: tuple[str, ...]) -> tuple[Axis, ...]:
            return tuple(a for n in names if (a := axes[n]))

        match t:
            case Shape():
                return Tensor(tuple(dict.fromkeys((*get(t.names), *more))))
            case Group():
                return Weights(t.cls, get(t.names), more, path)
            case Layers():
                return Stacked(get((t.axis,))[0], Weights(t.group.cls, get(t.group.names), more, path))

    def number(self, f: Frame, node: ast.AST, s: Axis, n: Any) -> int:
        if not isinstance(n, int) or isinstance(n, bool):
            self.wrong(f, node, f"an entry of {s.name} is a number, not {n!r}")
            raise Reported
        if s.size is not None and not -s.size <= n < s.size:
            self.wrong(f, node, f"{s.name} has the entries 0 to {s.size - 1}, so there is no {n}")
            raise Reported
        if n < 0 and s.size is None:
            raise Reported
        return n + (s.size or 0) if n < 0 else n

    def subscript(self, f: Frame, node: ast.Subscript) -> Expr:
        e = self.eval(f, node.value)
        match e.value:
            case Stacked(part=None) as s if isinstance(node.slice, ast.Slice):
                if s.axis.size is None:
                    raise Reported
                ends = [
                    None if n is None else self.setting(f, n, "a number of layers")
                    for n in (node.slice.lower, node.slice.upper, node.slice.step)
                ]
                r = self.compute(f, node, lambda: range(s.axis.size)[slice(*ends)])  # ty: ignore[invalid-argument-type]
                if not isinstance(r.value, Setting):
                    return r
                if r.value.value.step != 1:
                    return self.wrong(f, node, "layers can only go one after the other, from the first to the last")
                return Expr(Stacked(s.axis, s.group, (r.value.value.start, r.value.value.stop)), e.text)
            case Stacked(part=None) as s:
                n = self.eval(f, node.slice)
                if isinstance(n.value, Tensor):
                    return self.wrong(
                        f,
                        node,
                        f"the {s.axis.name} depends on a tensor",
                        f"write take({ast.unparse(node.value)}, {ast.unparse(node.slice)}, over=<axis>)",
                    )
                i = self.number(f, node.slice, s.axis, self.setting(f, node.slice, f"the {s.axis.name}"))
                return Expr(s.group, (*e.text, "[", s.axis, f"={i}]"))
            case Setting(value=v):
                if isinstance(node.slice, ast.Slice):
                    ends = [
                        None if n is None else self.setting(f, n, "an index") for n in (node.slice.lower, node.slice.upper, node.slice.step)
                    ]
                    return self.compute(f, node, operator.getitem, v, slice(*ends))
                return self.compute(f, node, operator.getitem, v, self.setting(f, node.slice, "an index"))
            case Unknown():
                return NOTHING
            case Tensor():
                return self.wrong(f, node, "a tensor has no [ ]", "write take(x, index, over=<axis>), or put(x, index, value, over=<axis>)")
        return self.wrong(f, node, f"this is {what(e.value)}, which has no [ ]")

    def binary(self, f: Frame, node: ast.BinOp) -> Expr:
        a, b = self.eval(f, node.left), self.eval(f, node.right)
        if UNKNOWN in (a.value, b.value):
            return NOTHING
        if isinstance(a.value, Setting) and isinstance(b.value, Setting):
            if huge(node.op, a.value.value, b.value.value):
                return self.wrong(f, node, "this is too large")
            return self.compute(f, node, BINARY[type(node.op)], a.value.value, b.value.value)
        match node.op:
            case ast.Add():
                sign = "+"
            case ast.Mult():
                sign = "*"
            case ast.MatMult():
                return self.wrong(
                    f,
                    node,
                    "a matrix product needs the axis to sum over",
                    f"write dot({ast.unparse(node.left)}, {ast.unparse(node.right)}, over=<axis>)",
                )
            case ast.Sub() | ast.Div():
                return self.wrong(f, node, "there is no subtraction or division yet")
            case _:
                return self.wrong(f, node, "only + and * can be used with tensors")
        x, a, y, b = self.two(f, node.left, node.right)
        if not (set(x.axes) <= set(y.axes) or set(y.axes) <= set(x.axes)):
            both = [ax.name for ax in x.axes if ax in y.axes]
            help = f"to multiply matrices, write dot({ast.unparse(node.left)}, {ast.unparse(node.right)}, over={both[0] if len(both) == 1 else f'({", ".join(both)})'})"
            return self.wrong(
                f,
                node,
                f"{sign} needs one side to have all axes of the other. Left is {shape(x.axes)}, right is {shape(y.axes)}",
                *([help] if both and sign == "*" else []),
            )
        v = Tensor(tuple(dict.fromkeys(x.axes + y.axes)))
        if sign == "+":
            return Expr(v, (*a.text, " + ", *b.inside("*", "*[")), "+")
        return Expr(v, (*a.inside("*"), " * ", *b.inside()), "*")

    # ---------------- calls ----------------

    def call(self, f: Frame, node: ast.Call) -> Expr:
        c = self.eval(f, node.func).value
        if c is UNKNOWN:
            return NOTHING
        fn = c.value if isinstance(c, Setting) else None
        name = ast.unparse(node.func)
        if isinstance(fn, FunctionType) and fn in ops.ALL:
            args = self.match(f, node, name, self.signature(fn))
            return getattr(self, "op_" + ops.ALL[fn], self.op_plain)(f, node, args, ops.ALL[fn])
        if isinstance(fn, FunctionType):
            return self.call_function(f, node, self.function(f, node, fn))
        if any(fn is b for b in BUILTINS):
            if node.keywords:
                return self.wrong(f, node, f"{name} can only have plain arguments here")
            if fn is len and len(node.args) == 1 and isinstance(s := self.eval(f, node.args[0]).value, Stacked) and s.axis.size is not None:
                return Expr(Setting(s.axis.size))
            return self.compute(f, node, fn, *(self.setting(f, a, f"what {name} gets") for a in node.args))
        if isinstance(fn, type) and issubclass(fn, Params):
            return self.wrong(f, node, "weights cannot be made in a function", "they are inputs of the model")
        if c and not isinstance(c, Setting):
            return self.wrong(f, node.func, f"{name} is {what(c)}, not a function")
        help = (
            "only model functions, the operations of moonlet, and "
            + ", ".join(b.__name__ for b in BUILTINS)
            + " can be called. Compute other settings before calling build"
        )
        return self.wrong(f, node.func, f"{name} cannot be called in a model function", help)

    def function(self, f: Frame | None, node: ast.AST | None, fn: FunctionType) -> Def:
        try:
            return self.reader.function(fn)
        except ModelError as e:
            if f is None or node is None:
                raise
            for p in e.problems:
                self.problems.append(p if p.place else dataclasses.replace(p, place=f.d.file.place(node), calls=self.calls))
            raise Reported from None

    def signature(self, fn: Any) -> list[Param]:
        c, defaults = fn.__code__, fn.__kwdefaults__ or {}
        n = c.co_argcount
        return [
            Param(name, None, None, (defaults[name],) if name in defaults else None, i >= n)  # ty: ignore[invalid-argument-type]
            for i, name in enumerate(c.co_varnames[: n + c.co_kwonlyargcount])
        ]

    def match(self, f: Frame, node: ast.Call, name: str, params: list[Param]) -> dict[str, ast.expr]:
        """Which argument is for which input, as Python does it."""
        out: dict[str, ast.expr] = {}
        places = [p for p in params if not p.keyword_only]
        usage = f"it is called as {name}({', '.join(p.name + ('=…' if p.keyword_only else '') for p in params if not (p.keyword_only and p.default))})"
        bad = False
        if len(node.args) > len(places):
            self.wrong(f, node.args[len(places)], f"{name} gets too many values", usage)
            raise Reported
        for p, a in zip(places, node.args):
            out[p.name] = a
        for k in node.keywords:
            to = next((p for p in params if p.name == k.arg and not p.positional_only), None)
            if to is None:
                self.wrong(f, k, f"{name} does not take {k.arg}", *(near(k.arg or "", [p.name for p in params]) or (usage,)))
                bad = True
            elif to.name in out:
                self.wrong(f, k, f"{name} gets {k.arg} twice", usage)
                bad = True
            else:
                out[to.name] = k.value
        missing = [p.name for p in params if p.name not in out and not p.default]
        if missing and not bad:
            self.wrong(f, node, f"{name} needs more: {', '.join(missing)}", usage)
        if missing or bad:
            raise Reported
        return out

    def op_plain(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.tensor(f, args.pop("x"))
        text: list = [name, "(", *x.text]
        for k, n in args.items():
            text += [f", {k}=", Mark(f.d.file, n, (self.has(f, n, t, "the value"),))]
        return Expr(t, (*text, ")"))

    def op_dot(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, a, y, b = self.two(f, args["a"], args["b"])
        over = self.choose(f, args["over"])
        nodes = over.elts if isinstance(over, (ast.Tuple, ast.List)) else [over]
        axes: list[Text] = []
        gone = []
        for n in nodes:
            gone.append(self.has(f, n, x, "the left side"))
            self.has(f, n, y, "the right side")
            axes.append((Mark(f.d.file, n, (gone[-1],)),))
        if not axes:
            return self.wrong(f, over, "dot needs at least one axis to sum over", "for a product of matching entries write *")
        v = Tensor(tuple(z for z in dict.fromkeys(x.axes + y.axes) if z not in gone))
        return Expr(v, (*a.inside("*["), " *[", *join(axes, ", "), "] ", *b.inside()), "*[")

    def op_top_k(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.tensor(f, args["x"])
        over = self.has(f, args["over"], t, "the value")
        k = self.setting(f, args["k"], "k")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            return self.wrong(f, args["k"], f"k has to be a number from 1, not {k!r}")
        to = self.new_axis(f, args["to"], k)
        v = Tensor(tuple(to if a is over else a for a in t.axes))
        return Expr(Several((v, v)), ("top_k(", *x.text, ", over=", over, ", k=", Mark(f.d.file, args["to"], (to, f":{k}")), ")"))

    def op_rename(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.tensor(f, args["x"])
        old = self.has(f, args["axis"], t, "the value")
        new = self.new_axis(f, args["to"], old.size)
        if new in t.axes:
            return self.wrong(f, args["to"], f"the value has an axis {new.name} already: {shape(t.axes)}")
        only: list[Text] = []
        same = self.choose(f, args["same"]) if "same" in args else None
        until = self.choose(f, args["until"]) if "until" in args else None
        none = lambda n: n is None or isinstance(n, ast.Constant) and n.value is None
        if same and not none(same):
            only.append(("same ", self.axis(f, same), "(", old, ", ", new, ")"))
        if until and not none(until):
            limit: Text
            if isinstance(until, ast.Subscript) and isinstance(until.value, ast.Name):
                self.tensor(f, until.value)
                limit = (until.value.id, "[", self.axis(f, until.slice), "]")
            else:
                limit = (self.axis(f, until),)
            only.append((new, " <= ", Mark(f.d.file, until, limit)))
        v = Tensor(tuple(new if a is old else a for a in t.axes))
        text = ("rename(", *x.text, ", ", old, " -> ", Mark(f.d.file, args["to"], (new,)))
        return Expr(v, (*text, *((" where ", *join(only, " and ")) if only else ()), ")"))

    def op_take(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, i, over = self.eval(f, args["x"]), self.eval(f, args["index"]), self.axis(f, args["over"])
        if UNKNOWN in (x.value, i.value):
            return NOTHING
        match x.value:
            case Tensor() as t:
                self.has(f, args["over"], t, "the table")
            case Stacked(axis=a, part=None) if a is not over:
                return self.wrong(f, args["over"], f"this is {what(x.value)}, so the axis has to be {a.name}")
            case Stacked(part=None):
                pass
            case v:
                return self.wrong(f, args["x"], f"a tensor or a Stack is needed here, but this is {what(v)}")
        if isinstance(i.value, Setting):
            n = self.number(f, args["index"], over, i.value.value)
            more: tuple[Axis, ...] = ()
            index: Text = (str(n),)
        else:
            ids, i = self.tensor(f, args["index"])
            more, index = ids.axes, i.text
        text: Text = (*x.inside(), "[", Mark(f.d.file, args["over"], (over,)), "=", *index, "]")
        if isinstance(x.value, Stacked):
            g = x.value.group
            return Expr(dataclasses.replace(g, more=(*more, *g.more)), text)
        return Expr(Tensor(tuple(dict.fromkeys((*more, *(a for a in x.value.axes if a is not over))))), text)

    def op_put(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.tensor(f, args["x"])
        _, i, _, v = self.two(f, args["index"], args["value"])
        over = self.has(f, args["over"], t, "the table")
        return Expr(t, (*x.inside(), "[", over, "=", *i.text, " <- ", *v.text, "]"))

    # ---------------- calls of model functions ----------------

    def call_function(self, f: Frame, node: ast.Call, d: Def) -> Expr:
        args = self.match(f, node, d.node.name, d.params)
        given = {k: (self.eval(f, n), n) for k, n in args.items()}
        r = self.enter(f, node, d, given)
        if r is None:
            return NOTHING
        call, results = r
        values = join([given[p.name][0].text for p in d.params if p.type], ", ")
        v = results[0] if len(results) == 1 else Several(results)
        return Expr(v, (call, "(", *values, Renamed(call), ")"))

    def enter(self, f: Frame, node: ast.AST, d: Def, given: dict[str, tuple[Expr, ast.expr]]) -> tuple[Call, tuple[Tensor, ...]] | None:
        """Evaluates a function for these inputs. Gives how to call it, and its results."""
        name = d.node.name
        up: Frame | None = f
        while up:
            if up.d is d:
                self.wrong(f, node, f"{name} calls itself", "a model function cannot do that. For layers, write a for loop")
                return None
            up = up.above
        if len(f.calls) >= MAX_CALLS:
            self.wrong(f, node, f"calls are nested more than {MAX_CALLS} deep")
            return None
        if not d.good:
            return None
        values: dict[str, Value] = {}
        bad = False
        for p in d.params:
            if p.name not in given:
                assert p.default
                if not fixed(p.default[0]):
                    self.report(
                        d.file,
                        p.node,
                        f"the default of {p.name} can change: it is a {type(p.default[0]).__name__}",
                        "use a tuple or a frozen dataclass",
                    )
                    bad = True
                values[p.name] = Setting(p.default[0])
                continue
            e, n = given[p.name]
            v = values[p.name] = e.value
            match p.type, v:
                case _, Unknown():
                    bad = True
                case (None, Setting()) | (Shape(), Tensor()) | (Group(), Weights()) | (Layers(), Stacked(part=None)):
                    pass
                case None, _:
                    self.wrong(
                        f,
                        n,
                        f"the input {p.name} of {name} gets {what(v)}, but has no type for it",
                        f"write {p.name}: {{…}} or {p.name}: <class based on Params> in the head of {name}",
                    )
                    bad = True
                case _:
                    self.wrong(f, n, f"the input {p.name} of {name} should be {ast.unparse(p.type.node)}, but is {what(v)}")  # ty: ignore[missing-union-attribute]
                    bad = True
        if not any(p.type for p in d.params):
            self.wrong(f, node, f"{name} gets no tensors, so it cannot be a function of the model", "compute settings before calling build")
            bad = True
        if bad:
            return None
        axes = self.bind(f, node, d, values)
        around: set[Axis] = set()
        for v in values.values():
            around |= axes_of(v)
        g = Frame(d, axes, values, ((name, f.d.file.place(node)), *f.calls), around, f)
        return self.run(g, node, f)

    def bind(self, f: Frame, node: ast.AST, d: Def, values: dict[str, Value]) -> dict[str, Axis | None]:
        """What the axes of a function are in this call.

        Weights decide first, because the axes of a class have an order. Then what is left of a shape, if it is only one
        axis. Then axes that have the same name here and there."""
        axes: dict[str, Axis | None] = dict.fromkeys(d.axes)
        name = d.node.name
        mentioned: dict[str, None] = {}

        def say(p: Param, message: str, *help: str) -> Reported:
            arg = next((k.value for k in node.keywords if k.arg == p.name), None) if isinstance(node, ast.Call) else None
            self.wrong(f, arg or node, message, *help)
            return Reported()

        def put(p: Param, n: str, a: Axis) -> None:
            if axes[n] not in (None, a):
                raise say(p, f"the axis {n} of {name} would be both {axes[n].name} and {a.name}")  # ty: ignore[missing-union-attribute]
            axes[n] = a

        shapes: list[tuple[Param, Shape, Tensor]] = []
        for p in d.params:
            match p.type, values[p.name]:
                case Shape() as t, Tensor() as v:
                    shapes.append((p, t, v))
                    mentioned |= dict.fromkeys(t.names)
                case (Group() as t, Weights() as v) | (Layers(group=t), Stacked(group=v)):
                    if isinstance(p.type, Layers):
                        put(p, p.type.axis, values[p.name].axis)  # ty: ignore[missing-union-attribute]
                    if t.cls is not v.cls:
                        raise say(p, f"the input {p.name} of {name} should be {t.cls.name}, but is {v.cls.name}")
                    for n, a in zip(t.names, v.axes, strict=True):
                        put(p, n, a)
        changed = True
        by_name = False
        while changed or not by_name:
            by_name, changed = not changed, False
            for p, t, v in shapes:
                here = [axes[n] for n in t.names if axes[n]]
                rest, left = [n for n in t.names if not axes[n]], [a for a in v.axes if a not in here]
                if (
                    len(set(here)) < len(here)
                    or any(a not in v.axes for a in here)
                    or len(rest) > len(left)
                    or (not t.open and len(rest) < len(left))
                ):
                    also = ", ".join(f"{n} is {axes[n].name} here" for n in t.names if axes[n] and axes[n].name != n)  # ty: ignore[missing-union-attribute]
                    raise say(
                        p,
                        f"the input {p.name} of {name} should be {ast.unparse(t.node)}, but is {shape(v.axes)}",
                        *([also] if also else []),
                    )
                if not t.open and len(rest) == 1:
                    axes[rest[0]], changed = left[0], True
                elif by_name:
                    for n in rest:
                        same = f.axes.get(n)
                        if same and same in left:
                            axes[n], changed = same, True
        for p, t, v in shapes:
            if missing := [n for n in t.names if not axes[n]]:
                free = [a.name for a in v.axes if a not in axes.values()]
                raise say(
                    p,
                    f"which of {', '.join(free)} is {' and which is '.join(missing)} in {name}?",
                    f"give the axes the same names here and in {name}",
                )
        # a function that has two names means two axes: x[a] * y[b] is not x[a] * y[a]
        seen: dict[Axis, str] = {}
        for n, bound in axes.items():
            if bound and bound in seen:
                self.wrong(
                    f, node, f"the axes {seen[bound]} and {n} of {name} would both be {bound.name}", "rename one of them before the call"
                )
                raise Reported
            if bound:
                seen[bound] = n
        for p, t, v in shapes:
            for also_here in v.axes:
                n = seen.get(also_here, "")
                if n and n not in t.names:
                    raise say(
                        p,
                        f"the input {p.name} of {name} has the axis {also_here.name} too, which is {n} in {name}, but is not in {ast.unparse(t.node)}",
                        f"write {n} there, or rename the axis before the call",
                    )
        return axes

    def run(self, g: Frame, node: ast.AST, f: Frame | None) -> tuple[Call, tuple[Tensor, ...]] | None:
        """Evaluates the body, and finds the function in the text that is the same, or adds it."""
        before, self.calls = self.calls, g.calls
        count = len(self.problems)
        d = g.d
        try:
            if not self.block(g, d.node.body[1:] if is_text(d.node.body[0]) else d.node.body):
                self.report(d.file, d.node, f"{d.node.name} ends without return", "with these settings, no return is reached")
                return None
            results = g.results or ()
            if UNKNOWN in results or len(self.problems) > count:
                return None
            for v in results:
                assert isinstance(v, Tensor)
                if f and (lost := [a for a in v.axes if a not in g.around]):
                    self.report(
                        d.file,
                        d.node,
                        f"the result of {d.node.name} has the axis {lost[0].name}, which only exists inside it: {shape(v.axes)}",
                        "sum over it, or rename it to an axis of the inputs",
                    )
                    return None
            if f is None:
                # only now it is known which weights are read
                self.optional(d)
            inputs, tail = self.head(g, first=f is None)
        except Reported:
            return None
        finally:
            self.calls = before
        k, axes = key([*inputs, tail, *g.lines])
        full = (d.fn.__code__, id(d), k)
        if full not in self.functions:
            used = {a.name for a in axes}
            for t in g.lines:
                used |= below(t)
            self.functions[full] = Function(self.name if f is None else self.unique(d.node.name), inputs, tail, g.lines, axes, used)
        return Call(self.functions[full], tuple(axes)), results  # ty: ignore[invalid-explicit-return]

    def head(self, g: Frame, first: bool) -> tuple[list[Text], Text]:
        """The inputs, and the shape of the result. Types of inputs are only needed in the first function."""
        d = g.d
        inputs: list[Text] = []
        for p in d.params:
            if p.type:
                ty = (" : ", *self.write_type(p.type, g.axes, d.file)) if first else ()
                inputs.append((Mark(d.file, p.node, (p.name, *ty)),))
        out: list[Text] = []
        for t in d.returns or []:
            for n in t.node.elts if isinstance(t.node, ast.Set) else []:
                if isinstance(n, ast.Name):
                    self.axis(g, n)
            out.append((Mark(d.file, t.node, self.write_type(t, g.axes, d.file)),))
        closed = out and not any(t.open for t in d.returns or [])
        return inputs, (*((" -> ", *join(out, ", ")) if closed else ()), ":")

    # ---------------- lines ----------------

    def block(self, f: Frame, body: list[ast.stmt]) -> bool:
        """Did it return?"""
        for s in body:
            try:
                if self.line(f, s):
                    return True
            except Reported:
                if isinstance(s, (ast.If, ast.For)):
                    # what follows depends on it
                    raise
                for n in ast.walk(s):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        f.values[n.id] = UNKNOWN
        return False

    def write(self, f: Frame, s: ast.stmt, text: Text) -> None:
        f.lines.append((Mark(f.d.file, s, text),))
        if len(f.lines) > MAX_LINES:
            self.wrong(f, s, f"this function has more than {MAX_LINES} lines")
            raise ModelError(self.problems)

    def line(self, f: Frame, s: ast.stmt) -> bool:
        self.spend(f, s)
        match s:
            case ast.Assign(targets=[target], value=value):
                self.assign(f, s, names_of(target) or [], value, None)
            case ast.AnnAssign(target=ast.Name() as target, annotation=note, value=ast.expr() as value):
                self.assign(f, s, [target], value, note)
            case ast.Return(value=ast.expr() as value):
                self.leave(f, s, value)
                return True
            case ast.If(test=test, body=a, orelse=b):
                return self.block(f, a if self.setting(f, test, "a condition") else b)
            case ast.For():
                return self.loop(f, s)
        return False

    def assign(self, f: Frame, s: ast.stmt, names: list[ast.Name], value: ast.expr, note: ast.expr | None) -> None:
        if len(names) > 1 and isinstance(value, (ast.Tuple, ast.List)):
            self.wrong(f, value, "several values cannot be given names in one line", "write one line for each")
            raise Reported
        e = self.eval(f, value)
        v = e.value
        ty: Text = ()
        if note:
            t = self.reader.read_type(f.d.file, note, f.d.axes, lambda n: None, f.d.node.name)
            if not isinstance(t, Shape) or t.open or not isinstance(v, (Tensor, Unknown)):
                self.wrong(f, note, "only a tensor can have a type here, and it is a shape like {tok, hidden}")
                raise Reported
            for n in ast.walk(note):
                if isinstance(n, ast.Name):
                    self.axis(f, n)
            ty = (" : ", Mark(f.d.file, note, self.write_type(t, f.axes, f.d.file)))
        if v is UNKNOWN:
            raise Reported
        if isinstance(v, Setting):
            all: Any = (v.value,)
            if len(names) > 1:
                r = self.compute(f, value, tuple, v.value).value
                if not isinstance(r, Setting):
                    raise Reported
                all = r.value
            values: tuple[Value, ...] = tuple(map(Setting, all))
        else:
            values = v.values if isinstance(v, Several) else (v,)
        if len(values) != len(names):
            self.wrong(
                f,
                value,
                f"the right side has {len(values)} value{'s' * (len(values) != 1)}, but the left side has {len(names)} name{'s' * (len(names) != 1)}",
            )
            raise Reported
        if isinstance(v, Stacked) and v.part:
            self.wrong(f, value, "a part of the layers can only be used in for … in …:")
            raise Reported
        f.values |= {n.id: x for n, x in zip(names, values, strict=True)}
        if not isinstance(v, Setting) and all_good([self.reader.name(f.d.file, n, n.id) for n in names]):
            left = join([(Mark(f.d.file, n, (n.id,)),) for n in names], ", ")
            self.write(f, s, (*left, *ty, " = ", *e.text))

    def leave(self, f: Frame, s: ast.stmt, value: ast.expr) -> None:
        all = value.elts if isinstance(value, ast.Tuple) else [value]
        results: list[Value] = []
        texts: list[Text] = []
        for n in all:
            e = self.eval(f, n)
            if isinstance(e.value, Several):
                self.wrong(f, n, f"this is {what(e.value)}", "give each a name first: a, b = …")
            elif not isinstance(e.value, (Tensor, Unknown)):
                self.wrong(f, n, f"a model function returns tensors, but this is {what(e.value)}")
            results.append(e.value if isinstance(e.value, Tensor) else UNKNOWN)
            texts.append(e.text)
        if not all:
            self.wrong(f, value, "a model function has to return a tensor")
            results = [UNKNOWN]
        self.write(f, s, ("return ", *join(texts, ", ")))
        f.results = tuple(results)

    def loop(self, f: Frame, s: ast.For) -> bool:
        over = self.eval(f, s.iter).value
        names = names_of(s.target) or []
        match over:
            case Unknown():
                raise Reported
            case Stacked():
                self.layers(f, s, over, names)
                return False
            case Setting(value=v):
                r = self.compute(f, s.iter, iter, v).value
                if not isinstance(r, Setting):
                    raise Reported
                for x in r.value:
                    self.spend(f, s)
                    all: tuple[Any, ...] = (x,)
                    if isinstance(s.target, ast.Tuple):
                        t = self.compute(f, s.target, tuple, x).value
                        all = t.value if isinstance(t, Setting) else ()
                    if len(all) != len(names):
                        self.wrong(f, s.target, f"there are {len(names)} names for {len(all)} values")
                        raise Reported
                    f.values |= {n.id: Setting(x) for n, x in zip(names, all, strict=True)}
                    if self.block(f, s.body):
                        return True
                return False
        self.wrong(
            f,
            s.iter,
            f"a loop needs a Stack or something known now, but this is {what(over)}",
            "the number of rounds cannot depend on a tensor",
        )
        raise Reported

    def layers(self, f: Frame, s: ast.For, stack: Stacked, names: list[ast.Name]) -> None:
        """`for q in p.layers: x = block(x, q, …)` stays a loop in the text."""
        shape_of_it = "x = block(x, p, …), with what goes from layer to layer first"
        match s.body, names:
            case [ast.Assign(targets=[target], value=ast.Call() as call)], [var] if not isinstance(s.target, ast.Tuple):
                carried = [n.id for n in names_of(target) or []]
            case _, [_] if not isinstance(s.target, ast.Tuple):
                self.wrong(
                    f,
                    s.body[1] if len(s.body) > 1 else s.body[0],
                    "a loop over layers has to be one call of a function",
                    f"put the lines in a function, and write {shape_of_it}",
                    f"or write out the layers: for i in range(len({ast.unparse(s.iter)})):",
                )
                raise Reported
            case _:
                self.wrong(
                    f,
                    s.target,
                    "a loop over layers gives one group of weights each time",
                    f"for the number of the layer, write for i in range(len({ast.unparse(s.iter)})):",
                )
                raise Reported
        if var.id in carried:
            self.wrong(f, var, f"{var.id} is the layer, and also what goes from layer to layer", "give one of them another name")
            raise Reported
        c = self.eval(f, call.func).value
        if c is UNKNOWN:
            raise Reported
        if not isinstance(c, Setting) or not isinstance(c.value, FunctionType) or c.value in ops.ALL:
            self.wrong(f, call, "a loop over layers has to call a model function", f"write a function, and {shape_of_it}")
            raise Reported
        d = self.function(f, call, c.value)
        args = self.match(f, call, d.node.name, d.params)
        inputs = [p for p in d.params if p.type]
        if [n.id if isinstance(n := args.get(p.name), ast.Name) else None for p in inputs[: len(carried)]] != carried or len(
            set(carried)
        ) < len(carried):
            self.wrong(
                f,
                call,
                f"{', '.join(carried)} goes from layer to layer, so {d.node.name} has to get it first and return it",
                f"write {shape_of_it}",
            )
            raise Reported
        given: dict[str, tuple[Expr, ast.expr]] = {}
        path = self.eval(f, s.iter)
        before = f.values.get(var.id)
        whole = stack.part is None or stack.part == (0, stack.axis.size)
        for i, p in enumerate(p for p in d.params if p.name in args):
            n = args[p.name]
            used = {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
            first = p in inputs[: len(carried)]
            if not first and used & set(carried):
                self.wrong(
                    f,
                    n,
                    f"{', '.join(sorted(used & set(carried)))} changes from layer to layer, so it can only be one of the first arguments",
                    f"compute this inside {d.node.name}",
                )
                raise Reported
            f.values[var.id] = stack.group
            e = self.eval(f, n)
            if var.id in used:
                root = n
                while isinstance(root, ast.Attribute):
                    root = root.value
                if not isinstance(root, ast.Name):
                    self.wrong(
                        f,
                        n,
                        f"in a loop over layers, a function can get {var.id} or a part of it, but nothing computed from it",
                        f"compute this inside {d.node.name}",
                    )
                    raise Reported
                parts = ast.unparse(n)[len(var.id) :]
                e = Expr(e.value, (Mark(f.d.file, n, (*path.text, parts)),))
            elif not isinstance(e.value, Setting) and stack.axis in axes_of(e.value):
                self.wrong(
                    f,
                    n,
                    f"every layer would only get its own part of this, because it has the axis {stack.axis.name}",
                    f"give another name to the axis, or write for i in range(len({ast.unparse(s.iter)})):",
                )
                raise Reported
            given[p.name] = (e, n)
        if stack.part and stack.part[0] >= stack.part[1]:
            r = None
        elif (r := self.enter(f, call, d, given)) is None:
            raise Reported
        f.values.pop(var.id, None)
        if before is not None:
            f.values[var.id] = UNKNOWN
        if r is None:
            return
        ref, results = r
        if len(results) != len(carried):
            self.wrong(
                f, call, f"{d.node.name} returns {len(results)} value{'s' * (len(results) != 1)}, but {len(carried)} go from layer to layer"
            )
            raise Reported
        texts = [given[p.name][0].text for p in inputs]
        start, rest = join(texts[: len(carried)], ", "), join(texts[len(carried) :], ", ")
        by = "" if not rest else ", " if len(carried) == 1 else " ; "
        part = () if whole or stack.part is None else (f"[{stack.part[0]}..{stack.part[1] - 1}]",)
        left = join([(Mark(f.d.file, n, (n.id,)),) for n in names_of(target) or []], ", ")
        self.write(
            f,
            s.body[0],
            (*left, " = repeat ", ref, " over ", Mark(f.d.file, s.iter, (stack.axis, *part)), " (", *start, by, *rest, Renamed(ref), ")"),
        )

    # ---------------- the text ----------------

    def write_type(self, t: Type, axes: Mapping[str, Axis | None], file: File) -> Text:
        match t:
            case Shape():
                return "{", *join([(a,) for n in t.names if (a := axes[n])], ", "), "}"
            case Layers():
                return *self.write_type(t.group, axes, file), " over ", axes[t.axis] or t.axis
        here = {n: a for n, m in zip(t.cls.axes, t.names, strict=True) if (a := axes[m])}
        if t.cls not in self.groups:
            name = self.unique(t.cls.name)
            lines: list[Text] = []
            self.groups[t.cls] = (name, here, lines)
            weights = {
                n: w
                for n, w in t.cls.weights.items()
                if not w.optional or any(n in r.get(t.cls.name, ()) for p, r in self.read.items() if self.places[p] is t.cls)
            }
            width = max(map(len, weights), default=0)
            for n, w in weights.items():
                lines.append((Mark(t.cls.file, w.node, (f"{n:{width}} : ", *self.write_type(w.type, here, t.cls.file))),))
            # groups come after what they contain
            self.groups[t.cls] = self.groups.pop(t.cls)
        name, first, _ = self.groups[t.cls]
        other = [f"{first[n].name}={a.name}" for n, a in here.items() if first[n] is not a]
        return (name + (f"({', '.join(other)})" if other else ""),)

    def optional(self, d: Def) -> None:
        """Finds every group in the inputs, and checks that all of one class have the same weights."""
        seen: dict[Class, tuple[str, set[str]]] = {}

        def walk(t: Type, path: str, above: tuple[Class, ...]) -> None:
            if isinstance(t, Layers):
                t = t.group
            if not isinstance(t, Group):
                return
            c = t.cls
            if c in above:
                self.report(c.file, c.node, f"{c.name} contains itself")
                raise Reported
            self.places[path] = c
            read = self.read.get(path, {}).get(c.name, set())
            other, all = seen.setdefault(c, (path, read))
            for n in sorted(read ^ all):
                a, b = (path, other) if n in read else (other, path)
                self.report(
                    c.file,
                    c.weights[n].node,
                    f"the model reads {n} in {a}, but not in {b}, so {c.name} would have two meanings",
                    "write two classes",
                )
            for n, w in c.weights.items():
                if not w.optional or n in read:
                    walk(w.type, f"{path}.{n}", (*above, c))

        for p in d.params:
            if p.type:
                walk(p.type, p.name, ())

    def model(self, model: Any, sizes: Mapping[str, int], settings: dict[str, Any]) -> Model:
        if not isinstance(model, FunctionType):
            wrapped = getattr(model, "__wrapped__", None)
            help = (
                (f"it is wrapped around {wrapped.__qualname__}. Give build that function",)
                if isinstance(wrapped, FunctionType)
                else ("write it with def",)
            )
            raise ModelError([Problem(f"build needs a function, not {model!r}", help=help)])
        d = self.function(None, None, model)
        if not d.good:
            raise ModelError(self.problems)
        self.calls = ()
        name = d.node.name
        self.name = self.unique(name)
        used = {
            n
            for p in d.params
            if p.type
            for n in ([*p.type.names] if not isinstance(p.type, Layers) else [p.type.axis, *p.type.group.names])
        }
        for n, size in sizes.items():
            if n not in d.axes:
                self.problems.append(Problem(f"{name} has no axis {n}", d.file.place(d.node), near(n, d.axes)))
            elif n not in used:
                self.report(
                    d.file, d.axes[n], f"{n} is in no input of {name}, so it can get no size", "it has the size of what it is made of"
                )
            elif not isinstance(size, int) or isinstance(size, bool) or size < 1:
                self.report(d.file, d.axes[n], f"the size of {n} has to be a number from 1, not {size!r}")
            else:
                self.given[n] = Axis(n, size)
        axes: dict[str, Axis | None] = {n: self.given.setdefault(n, Axis(n)) if n in used else None for n in d.axes}
        values: dict[str, Value] = {}
        for p in d.params:
            if p.type:
                if p.name in settings:
                    self.report(d.file, p.node, f"{p.name} is an input of the model, not a setting", "leave it out in build")
                if isinstance(p.type, Shape) and p.type.open:
                    self.report(d.file, p.type.node, "the first function of a model has to name all axes: no ... here")
                values[p.name] = self.make(p.type, axes, (), p.name)
            elif p.name in settings:
                values[p.name] = Setting(settings[p.name])
            elif p.default:
                if not fixed(p.default[0]):
                    self.report(
                        d.file,
                        p.node,
                        f"the default of {p.name} can change: it is a {type(p.default[0]).__name__}",
                        "use a tuple or a frozen dataclass",
                    )
                values[p.name] = Setting(p.default[0])
            else:
                self.report(
                    d.file,
                    p.node,
                    f"the setting {p.name} has no value",
                    f"write build({name}, …, {p.name}=…). If it is a tensor, it needs a shape: {p.name}: {{…}}",
                )
        for n in [n for n in settings if n not in {p.name for p in d.params}]:
            self.problems.append(Problem(f"{name} has no input {n}", d.file.place(d.node), near(n, [p.name for p in d.params])))
        if not any(p.type for p in d.params):
            self.report(d.file, d.node, f"{name} has no tensors as inputs")
        if self.problems:
            raise ModelError(self.problems)
        g = Frame(d, axes, values, (), {a for a in axes.values() if a})
        r = self.run(g, d.node, None)
        if self.problems or r is None:
            raise ModelError(self.problems)
        return self.finish(d, axes)

    def finish(self, d: Def, axes: dict[str, Axis | None]) -> Model:
        page = Page()
        functions = list(self.functions.values())
        there: set[Axis] = set()
        for t in [t for g in self.groups.values() for t in g[2]] + [t for f in functions for t in (*f.inputs, f.tail, *f.lines)]:
            there |= seen_in(t)
        dims: list[Text] = []
        for n, a in axes.items():
            if a in there and n in self.given and self.given[n] is a:
                if a.size is None:
                    self.report(d.file, d.axes[n], f"the axis {n} has no size", f"write build({d.node.name}, {{{n!r}: …}})")
                dims.append((Mark(d.file, d.axes[n], (f"{n}:{a.size}",)),))
        if self.problems:
            raise ModelError(self.problems)
        if dims:
            page.add(("dim ", *join(dims, ", ")))
        for c, (title, _, lines) in self.groups.items():
            page.add(())
            page.add((Mark(c.file, c.node, (f"params {title}:",)),))
            for t in lines:
                page.add(t, "  ")
        for f in functions:
            page.add(())
            add_head(page, f)
            for t in f.lines:
                page.add(t, "  ")
        if page.lines[0] == "":
            del page.lines[0], page.marks[0]
        return Model(self.name, "\n".join(page.lines) + "\n", page)


def add_head(page: Page, f: Function) -> None:
    """In one line, or if that is long, with one input in each."""
    page.add((f"{f.name}(", *join(f.inputs, ", "), ")", *f.tail))
    if len(page.lines[-1]) <= 100:
        return
    del page.lines[-1], page.marks[-1]
    for i, t in enumerate(f.inputs):
        end = (")", *f.tail) if i == len(f.inputs) - 1 else (",",)
        page.add((*(() if i else (f"{f.name}(",)), *t, *end), " " * (len(f.name) + 1) if i else "")


def all_good(all: list[bool]) -> bool:
    return False not in all


def axes_of(v: Value) -> set[Axis]:
    match v:
        case Tensor():
            return set(v.axes)
        case Weights():
            return {*v.axes, *v.more}
        case Stacked():
            return {v.axis, *axes_of(v.group)}
    return set()


def seen_in(text: Text) -> set[Axis]:
    out: set[Axis] = set()
    for t in text:
        match t:
            case Axis():
                out.add(t)
            case Mark():
                out |= seen_in(t.parts)
            case Call():
                out |= {*t.axes}
    return out


def below(text: Text) -> set[str]:
    """The names of axes in the functions that are called."""
    out: set[str] = set()
    for t in text:
        match t:
            case Mark():
                out |= below(t.parts)
            case Call():
                out |= t.function.used
    return out


def build(model: Any, sizes: Mapping[str, int], /, **settings: Any) -> Model:
    """Reads `model` and the functions it calls, and writes them as a logical program.

    `sizes` has the size of each axis of `model`, and `settings` its inputs that are not tensors or weights. The result
    is text. It does not change when the settings or the files change later.
    """
    try:
        return Builder().model(model, sizes, settings)
    except RecursionError:
        raise ModelError(
            [Problem("a formula or a chain of calls is nested too deeply", help=("give parts of it names on lines of their own",))]
        ) from None
