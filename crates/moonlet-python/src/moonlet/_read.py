"""Reading the source of functions and classes: what they may contain, and the types in their heads."""

import ast
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import FunctionType
from typing import Any

from . import _native
from ._problem import near
from ._source import File, Sources
from .weights import Params, Stack

RESERVED, MAX_NAME = _native.names()
"""Words of the grammar of a logical program, and the length of its longest name."""

type Report = Callable[..., None]
"""Called with a file, a node, a message, and help."""


# ---------------- types ----------------


@dataclass(frozen=True)
class Shape:
    """`{tok, hidden}`, or `{hidden, ...}` with any other axes."""

    names: tuple[str, ...]
    open: bool
    node: ast.expr


@dataclass(frozen=True)
class Group:
    """`Mlp[hidden, ffn]`"""

    cls: Class
    names: tuple[str, ...]
    node: ast.expr


@dataclass(frozen=True)
class Layers:
    """`Stack[layer, Block[hidden]]`"""

    axis: str
    group: Group
    node: ast.expr


type Type = Shape | Group | Layers


@dataclass(frozen=True)
class Weight:
    type: Type
    optional: bool
    node: ast.AnnAssign


@dataclass(eq=False)
class Class:
    """A class of weights."""

    name: str
    file: File
    node: ast.ClassDef
    axes: tuple[str, ...]
    weights: dict[str, Weight] = field(default_factory=dict)


@dataclass(frozen=True)
class Param:
    name: str
    node: ast.arg
    type: Type | None
    """`None` for a setting."""
    default: tuple[Any] | None
    keyword_only: bool = False
    positional_only: bool = False


@dataclass(eq=False)
class Def:
    """A function of the model."""

    fn: FunctionType
    file: File
    node: ast.FunctionDef
    axes: Mapping[str, ast.type_param]
    params: list[Param]
    returns: list[Shape] | None
    names: dict[str, Any]
    """What the function uses from the functions around it."""
    good: bool

    @property
    def locals(self) -> set[str]:
        return {*self.fn.__code__.co_varnames, *self.fn.__code__.co_cellvars}


# ---------------- what a function may contain ----------------

STATEMENTS = (ast.Assign, ast.AnnAssign, ast.Return, ast.If, ast.For, ast.Pass)
EXPRESSIONS = (
    ast.Name,
    ast.Attribute,
    ast.Call,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)
WORDS: dict[type[ast.AST], tuple[str, ...]] = {
    ast.AugAssign: ("+= and the like cannot be used", "write x = x + y"),
    ast.While: ("while cannot be used", "write a for loop over range(…) or over the layers"),
    ast.Break: ("break cannot be used", "give the loop the right range"),
    ast.Continue: ("continue cannot be used", "put the rest of the loop in an if"),
    ast.FunctionDef: ("a function cannot be defined inside a model function", "define it outside"),
    ast.ClassDef: ("a class cannot be defined inside a model function", "define it outside"),
    ast.Import: ("import cannot be used inside a model function", "import at the top of the file"),
    ast.ImportFrom: ("import cannot be used inside a model function", "import at the top of the file"),
    ast.Lambda: ("lambda cannot be used", "write a function with def"),
    ast.NamedExpr: (":= cannot be used", "give the value a name on a line of its own"),
    ast.Starred: ("* cannot be used in a list of values", "write the values one by one"),
    ast.JoinedStr: ("f-strings cannot be used",),
    ast.Raise: ("raise cannot be used", "check settings before calling build"),
    ast.Assert: ("assert cannot be used", "check settings before calling build"),
    ast.Try: ("try cannot be used",),
    ast.With: ("with cannot be used",),
    ast.Match: ("match cannot be used", "write if and elif"),
    ast.Yield: ("yield cannot be used",),
    ast.Await: ("await cannot be used",),
    ast.ListComp: ("a list with for inside cannot be used", "write a for loop"),
    ast.GeneratorExp: ("a generator cannot be used", "write a for loop"),
    ast.Set: ("a set cannot be used in a formula", "a shape like {tok, hidden} belongs after a colon: h: {tok, hidden} = …"),
}


def names_of(target: ast.expr) -> list[ast.Name] | None:
    """The names in `x = …` or `x, y = …`."""
    all = target.elts if isinstance(target, ast.Tuple) else [target]
    return [n for n in all if isinstance(n, ast.Name)] if all and all_names(all) else None


def all_names(nodes: list[ast.expr]) -> bool:
    return all(isinstance(n, ast.Name) for n in nodes)


def is_text(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)


def scan(body: list[ast.stmt]) -> Iterator[tuple[ast.AST, tuple[str, ...]]]:
    """Everything that cannot be read, also in branches that are not taken now."""
    for s in body:
        if isinstance(s, ast.Expr):
            yield (
                s,
                (
                    "this line has no effect on the model: its value is not used",
                    "only assignments, return, if and for can be lines of a model function",
                ),
            )
            continue
        if not isinstance(s, STATEMENTS):
            yield s, WORDS.get(type(s), (f"{type(s).__name__.lower()} cannot be used in a model function",))
            continue
        inside: list[ast.expr | None] = []
        match s:
            case ast.Assign(targets=targets, value=value):
                if len(targets) > 1:
                    yield s, ("a = b = … cannot be used", "write one line for each name")
                elif names_of(targets[0]) is None:
                    yield targets[0], ("only names can be assigned to", "values do not change. To replace entries of a tensor, use put")
                inside = [value]
            case ast.AnnAssign(target=target, value=value):
                if not isinstance(target, ast.Name) or value is None:
                    yield s, ("a shape can only be given together with a value: h: {tok, hidden} = …",)
                inside = [value]
            case ast.Return(value=value):
                if value is None:
                    yield s, ("a model function has to return a tensor",)
                inside = [value]
            case ast.If(test=test, body=a, orelse=b):
                inside = [test]
                yield from scan(a)
                yield from scan(b)
            case ast.For(target=target, iter=it, body=a, orelse=b):
                if names_of(target) is None:
                    yield target, ("only names can be assigned to",)
                if b:
                    yield b[0], ("else after for cannot be used",)
                inside = [it]
                yield from scan(a)
        for e in inside:
            yield from scan_value(e)


def scan_value(e: ast.AST | None) -> Iterator[tuple[ast.AST, tuple[str, ...]]]:
    if e is None:
        return
    if not isinstance(e, EXPRESSIONS):
        yield e, WORDS.get(type(e), (f"this cannot be used in a model function: {type(e).__name__}",))
        return
    if isinstance(e, ast.keyword) and e.arg is None:
        yield e, ("** cannot be used in a call", "write the arguments one by one")
    for c in ast.iter_child_nodes(e):
        yield from scan_value(c)


# ---------------- reading ----------------


def cells(fn: object) -> dict[str, Any]:
    """What a function uses from the functions around it."""
    out = {}
    if isinstance(fn, FunctionType):
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
            try:
                out[name] = cell.cell_contents
            except ValueError:
                pass
    return out


class Reader:
    def __init__(self, report: Report) -> None:
        self.sources = Sources()
        self.report = report
        self.classes: dict[type, Class] = {}
        self.defs: dict[FunctionType, Def] = {}
        self.count = 0
        """How many problems there were so far."""

    def name(self, file: File, node: ast.AST, name: str) -> bool:
        """Can this be a name in the text?"""
        if name in RESERVED:
            self.report(file, node, f"'{name}' cannot be a name, because it is a word of the logical program", "choose another name")
        elif len(name) > MAX_NAME:
            self.report(file, node, f"this name is longer than {MAX_NAME} characters", "choose another name")
        else:
            return True
        return False

    def axes(self, file: File, node: ast.FunctionDef | ast.ClassDef) -> Mapping[str, ast.type_param]:
        out: dict[str, ast.type_param] = {}
        for p in node.type_params:
            if not isinstance(p, ast.TypeVar):
                self.report(file, p, "* cannot be used here: every axis needs a name", "a shape {hidden, ...} takes any other axes")
            elif p.bound or p.default_value:
                self.report(file, p, f"the axis {p.name} can have no type or default", "sizes are given to build")
            else:
                self.name(file, p, p.name)
            # also if something is wrong with it, so that its uses are not reported too
            if isinstance(p, ast.TypeVar):
                out[p.name] = p
        return out

    def read_type(self, file: File, node: ast.expr, axes: Mapping[str, ast.type_param], find: Callable[[str], Any], of: str) -> Type | None:
        """`None` if this is not the type of a tensor or of weights."""

        def axis(n: ast.expr) -> str | None:
            if isinstance(n, ast.Name) and n.id in axes:
                return n.id
            if isinstance(n, ast.Name):
                self.report(
                    file,
                    n,
                    f"{n.id} is not an axis of {of}",
                    *(near(n.id, axes) or (f"axes stand in brackets after the name: {of}[{', '.join([*axes, n.id])}]",)),
                )
            else:
                self.report(file, n, "an axis has to be a type parameter", f"sizes are given to build, and not in {of}")
            return None

        match node:
            case ast.Set(elts=elts):
                rest = [n for n in elts if not (isinstance(n, ast.Constant) and n.value is ...)]
                names = [axis(n) for n in rest]
                for i, n in enumerate(names):
                    if n and n in names[:i]:
                        self.report(file, rest[i], f"the axis {n} is twice in one shape")
                return Shape(tuple(dict.fromkeys(n for n in names if n)), len(rest) < len(elts), node)
            case ast.Dict(keys=[]):
                return Shape((), False, node)
            case ast.Dict():
                self.report(file, node, "a shape has only the names of axes: {tok, hidden}", "sizes are given to build")
                return Shape((), False, node)
            case ast.Constant(value=str()):
                self.report(file, node, "a type cannot be in quotes", "Python 3.14 does not need them")
                return Shape((), False, node)
        args: list[ast.expr] = []
        head = node
        if isinstance(node, ast.Subscript):
            head = node.value
            args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        cls: Any = None
        match head:
            case ast.Name(id=name):
                cls = find(name)
            case ast.Attribute(value=ast.Name(id=name), attr=attr):
                cls = getattr(find(name), attr, None)
        if not (isinstance(cls, type) and issubclass(cls, Params)):
            return None
        if cls is Stack:
            inner = self.read_type(file, args[1], axes, find, of) if len(args) == 2 else None
            if not isinstance(inner, Group):
                self.report(
                    file,
                    node,
                    "a Stack needs an axis and a group of weights: Stack[layer, Block[hidden]]",
                    "a stack of tensors is a tensor with one more axis",
                )
                raise Reported
            a = axis(args[0])
            if a is None:
                raise Reported
            return Layers(a, inner, node)
        if cls is Params:
            self.report(file, node, "Params says nothing about the weights", "write a class: class Mlp[hidden, ffn](Params)")
            raise Reported
        c = self.cls(cls)
        names = [axis(n) for n in args]
        if None in names:
            raise Reported
        if len(names) != len(c.axes):
            self.report(file, node, f"{c.name} has the axes [{', '.join(c.axes)}], but {len(names)} are given")
            raise Reported
        return Group(c, tuple(n for n in names if n), node)

    def cls(self, cls: type) -> Class:
        if cls in self.classes:
            return self.classes[cls]
        module = getattr(sys.modules.get(cls.__module__), "__dict__", {})
        annotate = cls.__annotate__
        if isinstance(annotate, FunctionType):
            module = annotate.__globals__
        file, node = self.sources.cls(cls, module)
        axes = self.axes(file, node)
        c = self.classes[cls] = Class(cls.__name__, file, node, tuple(axes))
        self.name(file, node, c.name)
        if [b for b in cls.__bases__ if b.__name__ != "Generic"] != [Params]:
            self.report(
                file,
                node,
                f"{c.name} can only be based on Params",
                "a group of weights can have another one as a part, but cannot extend it",
            )
        around = cells(annotate)

        def find(name: str) -> Any:
            return around.get(name, module.get(name))

        for s in node.body:
            if is_text(s) or isinstance(s, ast.Pass):
                continue
            if not isinstance(s, ast.AnnAssign) or not isinstance(s.target, ast.Name) or s.value is not None:
                self.report(
                    file,
                    s,
                    "a class of weights can only have lines like up: {hidden, ffn}",
                    "what depends on a setting is decided in the functions. A weight that is not always there has the type … | None",
                )
                continue
            t, optional = s.annotation, False
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.BitOr) and isinstance(t.right, ast.Constant) and t.right.value is None:
                t, optional = t.left, True
            if not self.name(file, s.target, s.target.id):
                continue
            if s.target.id in c.weights:
                self.report(file, s.target, f"there are two weights {s.target.id} in {c.name}")
            try:
                ty = self.read_type(file, t, axes, find, c.name)
            except Reported:
                continue
            if ty is None:
                self.report(
                    file,
                    t,
                    f"{s.target.id} has to be a shape or a class based on Params, not {ast.unparse(t)}",
                    "settings are arguments of functions",
                )
            elif isinstance(ty, Shape) and ty.open:
                self.report(file, t, "a weight has to have all its axes: no ... here")
            else:
                c.weights[s.target.id] = Weight(ty, optional, s)
        return c

    def function(self, fn: FunctionType) -> Def:
        if fn in self.defs:
            return self.defs[fn]
        file, node = self.sources.function(fn)
        before = self.count
        axes = self.axes(file, node)
        names = cells(fn.__annotate__) | cells(fn)
        d = self.defs[fn] = Def(fn, file, node, axes, [], None, names, True)
        self.name(file, node, node.name)

        def find(name: str) -> Any:
            return names.get(name, fn.__globals__.get(name))

        a = node.args
        for bad in (a.vararg, a.kwarg):
            if bad:
                help = (
                    ("this is what a decorator puts around a function. Give build the function itself",)
                    if fn.__name__ != node.name or hasattr(fn, "__wrapped__")
                    else ()
                )
                self.report(file, bad, "* and ** cannot be used in the head of a model function", *help)
        flat = [*a.posonlyargs, *a.args]
        defaults: dict[str, tuple[Any]] = {p.arg: (v,) for p, v in zip(reversed(flat), reversed(fn.__defaults__ or ()))}
        defaults |= {k: (v,) for k, v in (fn.__kwdefaults__ or {}).items()}
        for p in [*flat, *a.kwonlyargs]:
            ty = None
            if p.arg in axes:
                self.report(file, p, f"{p.arg} is an axis and an input of {node.name}", "give one of them another name")
            if p.annotation:
                try:
                    ty = self.read_type(file, p.annotation, axes, find, node.name)
                except Reported:
                    continue
            if ty:
                self.name(file, p, p.arg)
                if p.arg in defaults:
                    self.report(file, p, f"{p.arg} is a tensor or a group of weights, so it can have no default")
            d.params.append(Param(p.arg, p, ty, defaults.get(p.arg), p in a.kwonlyargs, p in a.posonlyargs))
        d.returns = self.returns(file, node, axes, find)
        body = node.body[1:] if is_text(node.body[0]) else node.body
        for node_, (message, *advice) in scan(body):
            self.report(file, node_, message, *advice)
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in axes:
                self.report(file, n, f"{n.id} is an axis of {node.name}, so it cannot be a value", "give one of them another name")
        d.good = self.count == before
        return d

    def returns(
        self, file: File, node: ast.FunctionDef, axes: Mapping[str, ast.type_param], find: Callable[[str], Any]
    ) -> list[Shape] | None:
        match node.returns:
            case None:
                return None
            case ast.Tuple(elts=all) | ast.Subscript(value=ast.Name(id="tuple"), slice=ast.Tuple(elts=all)):
                pass
            case one:
                all = [one]
        out = []
        for n in all:
            try:
                ty = self.read_type(file, n, axes, find, node.name)
            except Reported:
                continue
            if isinstance(ty, Shape):
                out.append(ty)
            else:
                self.report(file, n, "a function returns tensors, so this has to be a shape like {tok, hidden}")
        return out


class Reported(Exception):
    """The mistake is in the list already. What depends on it is left out."""
