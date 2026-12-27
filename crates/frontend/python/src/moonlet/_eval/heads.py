"""The `op` line of an operation that a model defines, from the shapes in its head and the rules of `@op`.

    @op(whole="over")
    def sort[*rest, over](x: {*rest, over}) -> {*rest, over}: ...

is `op sort x{*, over} -> {*, over} whole over`.
"""

import ast
import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import FunctionType
from typing import Any, TypeIs

from .. import _native
from .._source import NUMBERS, RESERVED, File, Param, Reported, Shape, cells, is_text
from .._tensor import Operation
from .._words import near
from .part import Part

type Piece = tuple[str, ast.AST]
"""Some characters of the `op` line, and what says them in Python."""


@dataclass(frozen=True)
class Head:
    pieces: list[Piece]
    """Up to the rules."""
    axes: Mapping[str, ast.type_param]
    old: list[str]
    """The axes of the inputs that have a name."""
    new: list[str]
    gone: list[str]
    """Those of `old` that no result has."""
    operands: list[str]


class Heads(Part):
    def read(self, op: Operation) -> tuple[_native.Definition, list[Param]] | None:
        """`None` if there is a mistake."""
        file, node = self.b.reader.sources.function(op.head)
        name, before = node.name, self.b.reader.count
        say = partial(self.b.report, file)
        self.as_loaded(op, file, node)
        # with this definition, only the name can be wrong
        for p in _native.definition(f"op {name} x{{*}} -> {{*}}")[1]:
            return say(node, p.message, "choose another name")
        head = self.head(op, file, node)
        rules = self.rules(op, file, node, head) if head else []
        if head is None or self.b.reader.count > before:
            return None
        d, problems = _native.definition("".join(text for text, _ in head.pieces + rules))
        for p in problems:
            at = at_column(head.pieces + rules, p.place[1] - 1) if p.place else node
            # what does not fit together has no place of its own in the line
            say(node.decorator_list[0] if at is node and rules else at, p.message)
        if d is None:
            return None
        body = node.body[1:] if is_text(node.body[0]) else node.body
        if any(not isinstance(s, ast.Pass) and ast.unparse(s) != "..." for s in body):
            return say(
                body[0],
                f"nothing would run this: what `{name}` computes is up to the device program",
                f"for a formula, remove `@op`{as_function(node)}",
                "only if a device program of yours computes it, write `...` here",
            )
        usual = op.head.__kwdefaults__ or {}
        values = [Param(n, ast.arg(n), None, None) for n in d.operands]
        named = [Param(k, ast.arg(k), None, (usual[k],) if k in usual else None, True) for k, *_ in d.arguments]
        return d, values + named

    def as_loaded(self, op: Operation, file: File, node: ast.FunctionDef) -> None:
        """A change of a shape or a rule does not change the code of the function, so `Sources` does not see it."""
        what = f"the operation `{node.name}`"
        if isinstance(annotate := op.head.__annotate__, FunctionType):
            c = annotate.__code__
            if c not in file.codes.get((c.co_name, c.co_firstlineno), []):
                raise file.changed(what)
        match node.decorator_list:
            case [ast.Call(args=[], keywords=given)]:
                pass
            case [ast.Name() | ast.Attribute()]:
                given = []
            case more:
                self.b.report(file, more[0], f"`op` has to be the only decorator of `{node.name}`")
                raise Reported
        if [k.arg for k in given] != [*op.rules]:
            self.b.report(file, node.decorator_list[0], f"the rules of `{node.name}` have to be written here: `@op(whole=…)`")
            raise Reported
        for k in given:
            try:
                now = ast.literal_eval(k.value)
            except ValueError:
                continue
            if now != op.rules[k.arg or ""]:
                raise file.changed(what)

    def head(self, op: Operation, file: File, node: ast.FunctionDef) -> Head | None:
        """`None` if more would be said about the same mistake."""
        name, a, reader, before = node.name, node.args, self.b.reader, self.b.reader.count
        say = partial(self.b.report, file)
        axes = reader.axes(file, node, own=True)
        around = cells(op.head.__annotate__) | cells(op.head)
        find = lambda n: around.get(n, op.head.__globals__.get(n))
        for bad in (a.vararg, a.kwarg):
            if bad:
                say(bad, f"`{name}` needs a name for each of its values, so `*` and `**` cannot be used here")
        for p in (*a.posonlyargs, *a.args, *a.kwonlyargs):
            if p.arg in axes:
                help = (
                    f"leave it out here: a call gives the axis by its name, `{p.arg}=…`"
                    if p in a.kwonlyargs
                    else "give one of them another name"
                )
                say(p, f"`{p.arg}` is an axis and an input of `{name}`", help)
        pieces: list[Piece] = [(f"op {name} ", node)]
        inputs: list[Shape] = []
        with_default = {p.arg for p in defaults(a)}
        for p in (*a.posonlyargs, *a.args):
            if (shape := self.input(file, node, p, axes, find)) is None:
                continue
            if p.arg in with_default:
                say(p, f"`{p.arg}` is no number, so it can have no default")
            pieces.append((f"{', ' if inputs else ''}{p.arg}{pattern(shape)}", p))
            inputs.append(shape)
        for p in a.kwonlyargs:
            kind = NUMBERS.get(ast.unparse(p.annotation)) if p.annotation else None
            if kind:
                pieces.append((f" {p.arg}={kind}", p))
            elif p.arg not in axes:
                help = "a value stands before the `*`, and an axis only in the brackets"
                say(p, f"after the `*` there are only numbers, `n: int` or `eps: float`, and not `{ast.unparse(p)}`", help)
        if not (a.posonlyargs or a.args or a.vararg):
            say(node, f"`{name}` gets no value", f"write its shape: `{name}[*rest](x: {{*rest}})`")
        results = reader.returns(file, node, axes, find) or []
        for r in results:
            self.closed(file, name, r)
            if r.stored and r.stored.along:
                say(
                    r.stored.node,
                    "what an operation computes cannot have a scale along an axis",
                    "write another type, and convert the result",
                )
        if reader.count > before:
            return None
        if not results:
            say(node, f"`{name}` does not say what it gives", f"write its shape before the `:`, such as `-> {pattern(inputs[0], '*rest')}`")
            return None
        for n, r in enumerate(results):
            pieces += [(", " if n else " -> ", r.node), (pattern(r), r.node)]
            if r.stored:
                pieces.append((f" {r.stored.name}", r.stored.node))
        used = {n for s in inputs + results for n in [*s.names, *(["*"] if s.open else [])]}
        for key, p in axes.items():
            if (key if key[0] != "*" else "*") not in used:
                say(p, f"`{key}` is in no shape of `{name}`", "leave it out")
        if star := next((key for key in axes if key[0] == "*"), None):
            for r in results:
                if r.open and not any(s.open for s in inputs):
                    say(r.node, f"no input of `{name}` has `{star}`, so no result can have it")
                elif not r.open and any(s.open for s in inputs):
                    say(
                        r.node,
                        f"`{star}` is missing in this result: every result has the axes without a name",
                        f"write `{pattern(dataclasses.replace(r, open=True), star)}`",
                    )
        if reader.count > before:
            return None
        own = dict.fromkeys(n for s in inputs for n in s.names)
        gone = [n for n in own if all(n not in r.names for r in results)]
        return Head(
            pieces, axes, [*own], [n for n in axes if n[0] != "*" and n not in own], gone, [p.arg for p in (*a.posonlyargs, *a.args)]
        )

    def input(
        self, file: File, node: ast.FunctionDef, p: ast.arg, axes: Mapping[str, ast.type_param], find: Callable[[str], Any]
    ) -> Shape | None:
        say = partial(self.b.report, file)
        try:
            ty = self.b.reader.read_type(file, p.annotation, axes, find, node.name) if p.annotation else None
        except Reported:
            return None
        if not isinstance(ty, Shape):
            if p.annotation and ast.unparse(p.annotation) in NUMBERS:
                say(p, f"`{p.arg}` is a number, so it has to stand after a `*`", f"write `*, {ast.unparse(p)}` behind the values")
            else:
                say(p, f"`{p.arg}` needs a shape", f"write `{p.arg}: {{*rest}}`, with `*rest` in the brackets after `{node.name}`")
            return None
        self.closed(file, node.name, ty)
        if ty.stored:
            say(ty.stored.node, f"`{node.name}` takes values of any type, so its inputs cannot say one", "only a result can")
        return ty

    def closed(self, file: File, name: str, shape: Shape) -> None:
        for n in ast.walk(shape.node):
            if isinstance(n, ast.Constant) and n.value is ...:
                self.b.report(
                    file, n, "the other axes of an operation need a name", f"write `*rest`, here and in the brackets after `{name}`"
                )

    def rules(self, op: Operation, file: File, node: ast.FunctionDef, head: Head) -> list[Piece]:
        """Those of `@op(…)`, in the order in which they are written there."""
        clauses: list[Piece] = []
        say = partial(self.b.report, file)
        [decorator] = node.decorator_list
        given = {k.arg: k.value for k in decorator.keywords} if isinstance(decorator, ast.Call) else {}

        def named(at: ast.expr, name: str, all: Sequence[str], what: str) -> ast.AST:
            """Where the name is written."""
            here = next((n for n in ast.walk(at) if isinstance(n, ast.Constant) and n.value == name), at)
            if name[:1] == "*":
                say(
                    here,
                    f"`{name}` can have no rule: each device computes its piece of these axes alone",
                    "an axis with a rule needs a name",
                )
            elif name not in all:
                say(here, f"`{node.name}` has no {what} `{name}`", *near(name, all))
            return here

        axes = head.old + head.new
        for word, value in op.rules.items():
            at = given[word]
            if word == "at_most":
                if not isinstance(value, Mapping) or not all(isinstance(n, str) for n in (*value, *value.values())):
                    say(at, "`at_most` takes axes by name", 'write `at_most={"k": "over"}` if `k` takes the place of `over`')
                    continue
                for new, old in value.items():
                    named(at, old, axes, "axis")
                    clauses.append((f"{new} <= {old}", named(at, new, axes, "axis")))
            elif word == "linear":
                groups = ((value,),) if isinstance(value, str) else value
                if not (isinstance(groups, tuple | list) and all(map(strings, groups))):
                    # `("a", "b")` could mean either
                    a, b = head.operands[:2] if len(head.operands) > 1 else ("a", "b")
                    say(
                        at,
                        "`linear` does not say which values can be parts of a sum together",
                        f'write `linear=(("{a}", "{b}"),)` if both have to be, as in `{a} + {b}`',
                        f'write `linear=(("{a}",), ("{b}",))` if only one of them can be, as in `{a} * {b}`',
                    )
                    continue
                for g in groups:
                    here = [named(at, n, head.operands, "input") for n in g]
                    clauses.append((f"linear {g[0]}" if len(g) == 1 else f"linear ({', '.join(g)})", here[0]))
            else:
                if not strings(names := several(value)):
                    say(at, f"`{word}` takes axes by name", f'write `{word}="a"` for one, or `{word}=("a", "b")` for several')
                    continue
                clauses += [(f"{word} {n}", named(at, n, axes, "axis")) for n in names]
        limits = op.rules.get("at_most", {})
        for k in head.new:
            if isinstance(limits, Mapping) and k not in limits:
                summed = several(op.rules.get("sum"))
                old = next((n for n in head.gone if not (strings(summed) and n in summed)), None)
                where = f"if it takes the place of `{old}`" if old else "where `over` is the axis of an input whose place it takes"
                say(
                    head.axes[k],
                    f"nothing says how long the new axis `{k}` can be",
                    f'add `at_most={{"{k}": "{old or "over"}"}}` to `@op`, {where}',
                )
        return [(f"{', ' if i else ' '}{text}", at) for i, (text, at) in enumerate(clauses)]


def several(value: object) -> object:
    """`"over"` is short for `("over",)`."""
    return (value,) if isinstance(value, str) else value


def strings(names: object) -> TypeIs[Sequence[str]]:
    return isinstance(names, tuple | list) and bool(names) and all(isinstance(n, str) for n in names)


def pattern(shape: Shape, star: str = "*") -> str:
    """`{over, *rest}` → `{*, over}`: in the line, `*` comes first."""
    return "{" + ", ".join([*([star] if shape.open else []), *shape.names]) + "}"


def at_column(pieces: list[Piece], column: int) -> ast.AST:
    for text, node in pieces:
        if column < len(text):
            return node
        column -= len(text)
    return pieces[-1][1]


def as_function(node: ast.FunctionDef) -> str:
    """How to write the model function with this head, in which `*rest` needs the name of an axis, or is `...` if no other axis has a name.

    `over` is a word of the text of a model, and only an `op` line can have it as a name, so it becomes `over_`."""
    names = [p.name for p in node.type_params if isinstance(p, ast.TypeVar)]
    alone = ast.FunctionDef(node.name, node.args, [ast.Pass()], returns=node.returns, type_params=node.type_params, lineno=1)
    head = ast.unparse(alone).split("\n")[0]
    for star in (p.name for p in node.type_params if isinstance(p, ast.TypeVarTuple)):
        head = head.replace(f"[*{star}]", "")
        head = re.sub(rf"\*{star}\b", star if names else "...", head)
    for n in {*names} & {*RESERVED}:
        head = re.sub(rf"\b{n}\b", f"{n}_", head)
    leave = f", leave {' and '.join(f'`{n}=`' for n in names)} out of the calls," if names else ""
    return f"{leave} and write {head}"


def defaults(a: ast.arguments) -> list[ast.arg]:
    flat = [*a.posonlyargs, *a.args]
    return flat[len(flat) - len(a.defaults) :]
