"""Reading functions and classes: the types in their heads, and whether their bodies can be read."""

import ast
import dataclasses
import sys
from collections.abc import Callable, Mapping
from types import FunctionType
from typing import Any

from .. import _native, dtypes
from ..dtypes import DType
from ..errors import codes, near, operation
from ..weights import Params, Stack
from .files import File, Sources
from .grammar import is_text, scan
from .imports import ADVICE
from .types import Class, Def, Group, Layers, Param, Shape, Stored, Type, Weight

RESERVED, MAX_NAME = _native.names()
"""Words of the grammar of a logical program, and the length of its longest name."""

NUMBERS = {"int": "number", "float": "decimal"}
"""The types of the numbers that an operation of one's own takes, and their words in its `op` line."""


# the names of PyTorch and NumPy
_OTHER = {"float64": "f64", "float32": "f32", "float16": "f16", "bfloat16": "bf16", "int64": "i64", "int32": "i32"}


type Report = Callable[..., None]
"""Called with a file, a node, a message, and help."""


class Reported(Exception):
    """The mistake is in the list already. What depends on it is left out."""


def definition(node: ast.FunctionDef) -> str:
    """What a head without a body needs. What becomes of the axes that a call names is for the user to say."""
    a = node.args
    if any(isinstance(p, ast.TypeVarTuple) for p in node.type_params):
        return "`@op` above it"
    numbers = [p for p in a.kwonlyargs if p.annotation and ast.unparse(p.annotation) in NUMBERS]
    axes = [p.arg for p in a.kwonlyargs if p not in numbers]
    written = [ast.unparse(p) + (f" = {ast.unparse(v)}" if v else "") for p, v in zip(a.kwonlyargs, a.kw_defaults) if p in numbers]
    return operation(node.name, [p.arg for p in (*a.posonlyargs, *a.args)], axes, written)


def how_to_import(written: str) -> str:
    """The help for something that is no element type: `i32` that was not imported, or `torch.int32`."""
    # also `"i32"`, in quotes
    last = written.rpartition(".")[2].strip("'\"")
    name = _OTHER.get(last, last)
    known = isinstance(getattr(dtypes, name, None), DType)
    line = f"`from moonlet.dtypes import {name if known else 'bf16'}`"
    return f"write `{name}`: {line}" if known and name != written else line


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
            self.report(file, node, f"`{name}` cannot be a name, because it is a word of the logical program", "choose another name")
        elif len(name) > MAX_NAME:
            self.report(file, node, f"this name is longer than {MAX_NAME} characters", "choose another name")
        else:
            return True
        return False

    def axes(self, file: File, node: ast.FunctionDef | ast.ClassDef, own: bool = False) -> Mapping[str, ast.type_param]:
        """`*rest` has the key `"*rest"`. Only an operation of one's own can have it."""
        out: dict[str, ast.type_param] = {}
        for p in node.type_params:
            if isinstance(p, ast.TypeVarTuple):
                if not own:
                    help = "a shape `{hidden, ...}` takes any other axes"
                    self.report(file, p, f"`*{p.name}` is only for the head of an operation, below `@op`", help)
                elif first := next((a for a in out if a[0] == "*"), None):
                    help = f"`{first}` stands for all axes without a name"
                    self.report(file, p, f"`{node.name}` has `{first}` already, so it cannot have `*{p.name}`", help)
                out[f"*{p.name}"] = p
            elif not isinstance(p, ast.TypeVar):
                self.report(file, p, "`*` cannot be used here: every axis needs a name", "a shape `{hidden, ...}` takes any other axes")
            elif p.bound or p.default_value:
                self.report(file, p, f"the axis `{p.name}` can have no type or default", "sizes are given to `build`")
            elif not own:
                # an `op` line can use these words, such as `over`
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
                    f"`{n.id}` is not an axis of `{of}`",
                    *(near(n.id, axes) or (f"axes stand in brackets after the name: `{of}[{', '.join([*axes, n.id])}]`",)),
                )
            else:
                self.report(file, n, "an axis has to be a type parameter", f"sizes are given to `build`, and not in `{of}`")
            return None

        match node:
            case ast.BinOp(left=left, op=ast.MatMult(), right=right):
                ty = self.read_type(file, left, axes, find, of)
                stored = self.read_dtype(file, right, axis, find)
                match ty:
                    case Layers(group=group):
                        inner, whole = group, lambda s: dataclasses.replace(ty, group=dataclasses.replace(group, stored=s), node=node)
                    case Shape() | Group():
                        inner, whole = ty, lambda s: dataclasses.replace(ty, stored=s, node=node)
                    case None:
                        return None
                if inner.stored:
                    self.report(file, right, "this has two element types", "write one")
                    raise Reported
                return whole(stored)
            case ast.Set(elts=elts):
                stars = [n for n in elts if isinstance(n, ast.Starred)]
                for n in stars:
                    if (star := ast.unparse(n)) not in axes:
                        help = near(star, axes) or (
                            f"it stands in brackets after the name of an operation: `{of}[{', '.join([star, *axes])}]`, below `@op`",
                        )
                        self.report(file, n, f"`{of}` has no `{star}`", *help)
                if len(stars) > 1:
                    self.report(
                        file, stars[1], f"`{ast.unparse(stars[1])}` cannot be used here: this shape has `{ast.unparse(stars[0])}` already"
                    )
                rest = [n for n in elts if n not in stars and not (isinstance(n, ast.Constant) and n.value is ...)]
                names = [axis(n) for n in rest]
                for i, n in enumerate(names):
                    if n and n in names[:i]:
                        self.report(file, rest[i], f"the axis `{n}` is twice in one shape")
                return Shape(tuple(dict.fromkeys(n for n in names if n)), len(rest) < len(elts), node)
            case ast.Dict(keys=[]):
                return Shape((), False, node)
            case ast.Dict():
                self.report(file, node, "a shape has only the names of axes: `{tok, hidden}`", "sizes are given to `build`")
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
        name = ""
        match head:
            case ast.Name(id=name):
                cls = find(name)
            case ast.Attribute(value=ast.Name(id=name), attr=attr):
                cls = getattr(find(name), attr, None)
        if not (isinstance(cls, type) and issubclass(cls, Params)):
            return None
        if not file.imports.allows(name, find(name)):
            self.report(
                file,
                head,
                f"`{name}` comes from an import that a program did",
                ADVICE,
            )
            raise Reported
        if cls is Stack:
            inner = self.read_type(file, args[1], axes, find, of) if len(args) == 2 else None
            if not isinstance(inner, Group):
                self.report(
                    file,
                    node,
                    "a `Stack` needs an axis and a group of weights: `Stack[layer, Block[hidden]]`",
                    "a stack of tensors is a tensor with one more axis",
                )
                raise Reported
            a = axis(args[0])
            if a is None:
                raise Reported
            return Layers(a, inner, node)
        if cls is Params:
            self.report(file, node, "`Params` says nothing about the weights", "write a class: `class Mlp[hidden, ffn](Params)`")
            raise Reported
        c = self.cls(cls)
        names = [axis(n) for n in args]
        if None in names:
            raise Reported
        if len(names) != len(c.axes):
            self.report(file, node, f"`{c.name}` has the axes {codes(c.axes)}, but {len(names)} are given", *self.full(c, args, axes, of))
            raise Reported
        return Group(c, tuple(n for n in names if n), node)

    def full(self, c: Class, args: list[ast.expr], axes: Mapping[str, ast.type_param], of: str) -> list[str]:
        """How to write a class whose axes were left out. Whoever wrote some has other names for them."""
        if args:
            return []
        new = [a for a in c.axes if a not in axes]
        add = f"and add {codes(new)} to the brackets after `{of}`: `{of}[{', '.join([*axes, *new])}]`" if new else ""
        return [f"write `{c.name}[{', '.join(c.axes)}]`" + (f", {add}" if add else "")]

    def read_dtype(self, file: File, node: ast.expr, axis: Callable[[ast.expr], str | None], find: Callable[[str], Any]) -> Stored:
        """`bf16` or `nvfp4(hidden)`, after the @."""
        head, args = (node.func, node.args) if isinstance(node, ast.Call) and not node.keywords else (node, [])
        v: Any = None
        name = ""
        match head:
            case ast.Name(id=name):
                v = find(name)
            case ast.Attribute(value=ast.Name(id=name), attr=attr):
                v = getattr(find(name), attr, None)
        if not isinstance(v, DType) or len(args) > 1:
            self.report(file, node, f"after the `@` comes an element type, not `{ast.unparse(node)}`", how_to_import(ast.unparse(node)))
            raise Reported
        if not file.imports.allows(name, find(name)):
            self.report(file, head, f"`{name}` comes from an import that a program did", ADVICE)
            raise Reported
        along = axis(args[0]) if args else None
        if args and along is None:
            raise Reported
        return Stored(v.name, along, node)

    def cls(self, cls: type) -> Class:
        if cls in self.classes:
            return self.classes[cls]
        module = getattr(sys.modules.get(cls.__module__), "__dict__", {})
        annotate = cls.__annotate__
        if isinstance(annotate, FunctionType):
            module = annotate.__globals__
        file, node = self.sources.cls(cls, module)
        axes = self.axes(file, node)
        c = self.classes[cls] = Class(cls.__name__, file, node, tuple(a for a in axes if a[0] != "*"))
        self.name(file, node, c.name)
        if [b for b in cls.__bases__ if b.__name__ != "Generic"] != [Params]:
            self.report(
                file,
                node,
                f"`{c.name}` can only be based on `Params`",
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
                    "a class of weights can only have lines like `up: {hidden, ffn}`",
                    "what depends on a setting is decided in the functions. A weight that is not always there has the type `… | None`",
                )
                continue
            t, optional = s.annotation, False
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.BitOr) and isinstance(t.right, ast.Constant) and t.right.value is None:
                t, optional = t.left, True
            if not self.name(file, s.target, s.target.id):
                continue
            if s.target.id in c.weights:
                self.report(file, s.target, f"there are two weights `{s.target.id}` in `{c.name}`")
            try:
                ty = self.read_type(file, t, axes, find, c.name)
            except Reported:
                continue
            if ty is None:
                self.report(
                    file,
                    t,
                    f"`{s.target.id}` has to be a shape or a class based on `Params`, not `{ast.unparse(t)}`",
                    "settings are arguments of functions",
                )
            elif isinstance(ty, Shape) and ty.open:
                self.report(file, t, "a weight has to have all its axes: no `...` here")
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
                    ("this is what a decorator puts around a function. Give `build` the function itself",)
                    if fn.__name__ != node.name or hasattr(fn, "__wrapped__")
                    else ()
                )
                self.report(file, bad, "`*` and `**` cannot be used in the head of a model function", *help)
        flat = [*a.posonlyargs, *a.args]
        defaults: dict[str, tuple[Any]] = {p.arg: (v,) for p, v in zip(reversed(flat), reversed(fn.__defaults__ or ()))}
        defaults |= {k: (v,) for k, v in (fn.__kwdefaults__ or {}).items()}
        for p in [*flat, *a.kwonlyargs]:
            ty = None
            if p.arg in axes:
                self.report(file, p, f"`{p.arg}` is an axis and an input of `{node.name}`", "give one of them another name")
            if p.annotation:
                try:
                    ty = self.read_type(file, p.annotation, axes, find, node.name)
                except Reported:
                    # it is still an input, which a call gives
                    d.params.append(Param(p.arg, p, None, defaults.get(p.arg), p in a.kwonlyargs, p in a.posonlyargs))
                    continue
            if ty:
                self.name(file, p, p.arg)
                if p.arg in defaults:
                    self.report(file, p, f"`{p.arg}` is a tensor or a group of weights, so it can have no default")
            d.params.append(Param(p.arg, p, ty, defaults.get(p.arg), p in a.kwonlyargs, p in a.posonlyargs))
        d.returns = self.returns(file, node, axes, find)
        body = node.body[1:] if is_text(node.body[0]) else node.body
        if all(isinstance(s, ast.Pass) or ast.unparse(s) == "..." for s in body):
            own = f"only if a device program of yours computes it, write {definition(node)}, with `op` from `moonlet.ops`"
            self.report(file, node, f"`{node.name}` has no body, so it computes nothing", "write its formula as the body", own)
            d.empty = True
            body = []
        for node_, (message, *advice) in scan(body):
            self.report(file, node_, message, *advice)
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in axes:
                self.report(file, n, f"`{n.id}` is an axis of `{node.name}`, so it cannot be a value", "give one of them another name")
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
                self.report(file, n, "a function returns tensors, so this has to be a shape like `{tok, hidden}`")
        return out
