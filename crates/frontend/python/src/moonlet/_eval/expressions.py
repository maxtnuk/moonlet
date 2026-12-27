"""Formulas, from the top down."""

import ast
import math
import operator
from collections.abc import Sequence
from inspect import signature
from types import ModuleType
from typing import Any

from .. import _native, ops
from .._instead import elsewhere, no_operation
from .._source import Reported
from .._text import Axis, Mark, UpTo, concat
from .._words import codes, near
from .part import Part
from .settings import BINARY, COMPARE, OPS, UNARY, huge
from .values import NOTHING, UNKNOWN, Expr, Frame, Setting, Several, Stacked, Tensor, Unknown, Weights, shape, what


class Expressions(Part):
    def eval(self, f: Frame, node: ast.expr) -> Expr:
        """Problems are reported, and give an unknown value."""
        try:
            e = self.apply(f, node)
        except Reported:
            return NOTHING
        return Expr(e.value, Mark(f.d.file, node, e.text), e.kind)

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
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}")
            case Setting():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}")
            case Weights():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}", f"it has {codes(e.value.cls.weights)}")
            case Several() | Stacked():
                self.wrong(f, node, f"a tensor is needed here, but this is {what(e.value)}")
        raise Reported

    def two(self, f: Frame, a: ast.expr, b: ast.expr) -> tuple[Tensor, Expr, Tensor, Expr]:
        """The two sides, both of them computed so that mistakes in both are found."""
        all = []
        for n in (a, b):
            try:
                all.append(self.tensor(f, n))
            except Reported:
                pass
        if len(all) < 2:
            raise Reported
        return *all[0], *all[1]

    def has(self, f: Frame, node: ast.expr, v: Tensor, side: str, written: ast.expr | None = None, help: Sequence[str] = ()) -> Axis:
        """`written`: the side of a product."""
        a = self.b.names.axis(f, node)
        if a not in v.axes:
            before = next((n for n, x in f.axes.items() if x and x is self.b.names.renamed.get(a) and x in v.axes), None)
            # the other side was renamed, and this one forgotten
            help = help or (
                [f"if this is to be summed over its `{before}`, write `rename({ast.unparse(written)}, {before}, to={ast.unparse(node)})`"]
                if before and written
                else []
            )
            self.wrong(f, node, f"there is no axis `{a.name}` in {side} `{shape(v.axes)}`", *help)
            raise Reported
        return a

    def fits(self, f: Frame, node: ast.AST, want: Tensor, v: Tensor, what: str, rows: tuple[str, str], *help: str) -> bool:
        """`rows` names both where their shapes are compared. The checker of the text finds it too, but whoever only builds and prints a model does not start that."""
        good = set(want.axes) == set(v.axes)
        if not good:
            message, shapes = _native.mismatch(what, *(_native.Row(n, t.names()) for n, t in zip(rows, (want, v), strict=True)))
            self.wrong(f, node, message, *help, shapes=shapes)
        return good

    def apart(self, f: Frame, node: ast.AST, sign: str, x: Tensor, y: Tensor, *help: str) -> Expr:
        message, shapes = _native.apart(sign, x.names(), y.names())
        return self.wrong(f, node, message, "one side has to have all axes of the other", *help, shapes=shapes)

    def choose(self, f: Frame, node: ast.expr) -> ast.expr:
        """Follows `a if setting else b`."""
        while isinstance(node, ast.IfExp):
            node = node.body if self.setting(f, node.test, "a condition") else node.orelse
        return node

    def apply(self, f: Frame, node: ast.expr) -> Expr:
        self.b.spend(f, node)
        match node:
            case ast.Constant(value=v):
                return Expr(Setting(v))
            case ast.Name():
                return Expr(self.b.names.find(f, node), node.id)
            case ast.IfExp():
                return self.eval(f, self.choose(f, node))
            case ast.Attribute():
                return self.attribute(f, node)
            case ast.Subscript():
                return self.subscript(f, node)
            case ast.Call():
                return self.b.calls.call(f, node)
            case ast.BinOp():
                return self.binary(f, node)
            case ast.Tuple(elts=all) | ast.List(elts=all):
                values = [self.setting(f, n, "a value in a tuple or list") for n in all]
                return Expr(Setting(tuple(values) if isinstance(node, ast.Tuple) else values))
            case ast.UnaryOp(op=op, operand=x):
                if isinstance(op, ast.USub) and isinstance((e := self.eval(f, x)).value, Tensor):
                    return Expr(e.value, concat(e.inside("*"), " * -1"), "*")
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

    def attribute(self, f: Frame, node: ast.Attribute) -> Expr:
        e, name = self.eval(f, node.value), node.attr
        match e.value:
            case Weights() as g:
                w = g.cls.weights.get(name)
                if w is None:
                    if self.b.problems and not g.cls.weights:
                        return NOTHING
                    return self.wrong(
                        f,
                        node,
                        f"`{ast.unparse(node.value)}` has no weight `{name}`. It has {codes(g.cls.weights)}",
                        *near(name, g.cls.weights),
                    )
                if w.optional:
                    self.b.groups.read.setdefault(g.path, {}).setdefault(g.cls.name, set()).add(name)
                v = self.b.groups.make(w.type, dict(zip(g.cls.axes, g.axes, strict=True)), g.more, f"{g.path}.{name}", g.stored)
                return Expr(v, concat(e.text, ".", name))
            case Stacked() as s:
                return self.wrong(
                    f, node, f"this is {what(s)}, so it has no `{name}`", "select one with `[number]`, or write `for … in …:`"
                )
            case Tensor() as t:
                return self.wrong(f, node, f"{what(t)} has no `{name}`", *self.function(name))
            case Several() as s:
                return self.wrong(f, node, f"this is {what(s)}", "give each a name first: `a, b = …`")
            case Setting(value=v) if v is ops and not hasattr(ops, name):
                return self.wrong(f, node, f"`moonlet.ops` has no `{name}`", *no_operation(name, ops.__all__))
            case Setting(value=v):
                r = self.compute(f, node, getattr, v, name)
                if isinstance(v, ModuleType) and isinstance(r.value, Setting):
                    return Expr(self.b.names.outside(f, node, f"{v.__name__}.{name}", r.value.value))
                return r
        return NOTHING

    def function(self, name: str) -> tuple[str, ...]:
        """What to write for a method of a tensor of PyTorch."""
        if fn := OPS.get(name):
            keys = "".join(f", {p.name}=…" for p in signature(fn).parameters.values() if p.kind is p.KEYWORD_ONLY and p.default is p.empty)
            return (f"operations are functions: write `{name}(x{keys})`, with `{name}` from `moonlet.ops`",)
        return elsewhere(name) or ("operations are functions: `softmax(x, over=…)`",)

    def layers(self, f: Frame, node: ast.AST, a: Axis) -> int:
        """How many layers there are, which has to be known now."""
        if isinstance(a.size, UpTo):
            self.wrong(
                f,
                node,
                f"the number of layers has to be known when the model is compiled, but `{a.name}` has only an upper bound",
                f"give `build` a number for `{a.name}`",
            )
        if not isinstance(a.size, int):
            raise Reported
        return a.size

    def number(self, f: Frame, node: ast.AST, s: Axis, n: Any) -> int:
        """An entry as it is written, also `-1` for the last one: the text of the model can say that too."""
        if not isinstance(n, int) or isinstance(n, bool):
            self.wrong(f, node, f"an entry of `{s.name}` is a number, not `{n!r}`")
            raise Reported
        if s.size is None and n >= 0:
            return n
        size = self.layers(f, node, s)
        if not -size <= n < size:
            self.wrong(f, node, f"`{s.name}` has the entries 0 to {size - 1}, so there is no `{n}`")
            raise Reported
        return n

    def subscript(self, f: Frame, node: ast.Subscript) -> Expr:
        e = self.eval(f, node.value)
        match e.value:
            case Stacked(part=None) as s if isinstance(node.slice, ast.Slice):
                size = self.layers(f, node, s.axis)
                ends = [
                    None if n is None else self.setting(f, n, "a number of layers")
                    for n in (node.slice.lower, node.slice.upper, node.slice.step)
                ]
                r = self.compute(f, node, lambda: range(size)[slice(*ends)])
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
                        f"the `{s.axis.name}` depends on a tensor",
                        f"write `take({ast.unparse(node.value)}, {ast.unparse(node.slice)}, over=<axis>)`",
                    )
                i = self.number(f, node.slice, s.axis, self.setting(f, node.slice, f"the `{s.axis.name}`"))
                return Expr(s.group, concat(e.text, "[", s.axis, f"={i}]"))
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
                return self.wrong(
                    f, node, "a tensor has no `[ ]`", "write `take(x, index, over=<axis>)`, or `put(x, index, value, over=<axis>)`"
                )
        return self.wrong(f, node, f"this is {what(e.value)}, which has no `[ ]`")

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
                    f"write `dot({ast.unparse(node.left)}, {ast.unparse(node.right)}, over=<axis>)`",
                )
            case ast.Sub():
                sign = "-"
            case ast.Div():
                sign = "/"
            case _:
                return self.wrong(f, node, "only `+`, `-`, `*` and `/` can be used with tensors")
        if isinstance(a.value, Setting) or isinstance(b.value, Setting):
            return self.with_number(f, node, sign, a, b)
        x, a, y, b = self.two(f, node.left, node.right)
        if x.apart(y):
            both = [ax.name for ax in x.axes if ax in y.axes]
            help = f"to multiply matrices, write `dot({ast.unparse(node.left)}, {ast.unparse(node.right)}, over={both[0] if len(both) == 1 else f'({", ".join(both)})'})`. To multiply without a sum, matching along {codes(both)}, write `outer({ast.unparse(node.left)}, {ast.unparse(node.right)})`"
            outer = f"to multiply each cell of one with each of the other, write `outer({ast.unparse(node.left)}, {ast.unparse(node.right)})`. A matrix product, `dot(…, over=<axis>)`, needs an axis that both have"
            return self.apart(f, node, sign, x, y, *([help if both else outer] if sign == "*" else []))
        v = Tensor(tuple(dict.fromkeys(x.axes + y.axes)))
        return self.signed(v, a, sign, b)

    def signed(self, v: Tensor, a: Expr, sign: str, b: Expr) -> Expr:
        if sign in "+-":
            return Expr(v, concat(a.text, f" {sign} ", b.inside("*", "*[")), "+")
        return Expr(v, concat(a.inside("*"), f" {sign} ", b.inside()), "*")

    def with_number(self, f: Frame, node: ast.BinOp, sign: str, a: Expr, b: Expr) -> Expr:
        """`x * eps`, where `eps` is a setting: it is written as the number that it is."""
        first = isinstance(a.value, Setting)
        n, x = (node.left, node.right) if first else (node.right, node.left)
        v, e = self.tensor(f, x)
        number = a.value.value if isinstance(a.value, Setting) else b.value.value if isinstance(b.value, Setting) else None
        c = self.written(f, n, number)
        if sign == "/" and not first and number == 0:
            return self.wrong(f, n, "this would divide by 0")
        if (sign == "*" or sign == "/" and first) and number in (math.inf, -math.inf):
            text = "a tensor cannot be multiplied by infinity" if sign == "*" else "infinity cannot be divided by a tensor"
            return self.wrong(f, n, text, "infinity can be added to a tensor, and stand in `maximum` and `minimum`")
        return self.signed(v, c, sign, e) if first else self.signed(v, e, sign, c)

    def written(self, f: Frame, node: ast.AST, number: Any) -> Expr:
        """A setting that stands where a tensor could be, as the number that it is."""
        text = self.b.operations.number(number)
        if text is None:
            self.wrong(f, node, f"a tensor or a number is needed here, but this is {what(Setting(number))}")
            raise Reported
        if abs(number) == math.inf and "inf" in f.values and not isinstance(f.values["inf"], Setting):
            text = "`inf` is a tensor in this function, and in the text of the model also a number"
            self.wrong(f, node, text, "give the tensor another name")
            raise Reported
        return Expr(Setting(number), Mark(f.d.file, node, text))
