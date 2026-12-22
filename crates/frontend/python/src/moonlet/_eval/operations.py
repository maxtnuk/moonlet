"""The operations of `moonlet.ops`: which axes the result has, and how it is written."""

import ast
import dataclasses
from types import FunctionType
from typing import Any

from .. import _native, ops
from .._source import Param, Reported
from .._text import Axis, Mark, Text, concat, join
from .part import Part
from .values import NOTHING, UNKNOWN, Expr, Frame, Setting, Several, Stacked, Tensor, shape, what

DECIMALS = frozenset(decimal for *_, decimal in _native.operations() if decimal)
"""The arguments that are numbers and not axes."""


class Operations(Part):
    def apply(self, f: Frame, node: ast.Call, fn: FunctionType, called: str) -> Expr:
        name = ops.ALL[fn]
        args = self.b.calls.match(f, node, called, self.signature(fn))
        return getattr(self, "op_" + name, self.op_plain)(f, node, args, name)

    def signature(self, fn: Any) -> list[Param]:
        c, defaults = fn.__code__, fn.__kwdefaults__ or {}
        n = c.co_argcount
        return [
            Param(name, None, None, (defaults[name],) if name in defaults else None, i >= n)  # ty: ignore[invalid-argument-type]
            for i, name in enumerate(c.co_varnames[: n + c.co_kwonlyargcount])
        ]

    def op_plain(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args.pop("x"))
        value = lambda k, n: self.decimal(f, n, k) if k in DECIMALS else self.b.expressions.has(f, n, t, "the value")
        options = [concat(k, "=", Mark(f.d.file, n, value(k, n))) for k, n in args.items()]
        return Expr(t, concat(name, "(", join(", ", [x.text, *options]), ")"))

    def decimal(self, f: Frame, node: ast.expr, name: str) -> str:
        n = self.b.expressions.setting(f, node, name)
        try:
            text = _native.decimal(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else None
        except OverflowError:  # an int that no float can hold
            text = None
        if text is None:
            self.wrong(f, node, f"{name} has to be a number that is at least 0, such as 1e-5, not {what(Setting(n))}")
            raise Reported
        return text

    def op_dot(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, a, y, b = self.b.expressions.two(f, args["a"], args["b"])
        over = self.b.expressions.choose(f, args["over"])
        nodes = over.elts if isinstance(over, (ast.Tuple, ast.List)) else [over]
        axes: list[Text] = []
        gone = []
        for n in nodes:
            gone.append(self.b.expressions.has(f, n, x, "the left side"))
            self.b.expressions.has(f, n, y, "the right side")
            axes.append(Mark(f.d.file, n, gone[-1]))
        if not axes:
            return self.wrong(f, over, "dot needs at least one axis to sum over", "for a product of matching entries write *")
        v = Tensor(tuple(z for z in dict.fromkeys(x.axes + y.axes) if z not in gone))
        return Expr(v, concat(a.inside("*["), " *[", join(", ", axes), "] ", b.inside()), "*[")

    def op_top_k(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        over = self.b.expressions.has(f, args["over"], t, "the value")
        k = self.b.expressions.setting(f, args["k"], "k")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            return self.wrong(f, args["k"], f"k has to be a number from 1, not {k!r}")
        to = self.b.names.new_axis(f, args["to"], k)
        v = Tensor(tuple(to if a is over else a for a in t.axes))
        new = Mark(f.d.file, args["to"], concat(to, f":{k}"))
        return Expr(Several((v, v)), concat("top_k(", x.text, ", over=", over, ", k=", new, ")"))

    def op_rename(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        old = self.b.expressions.has(f, args["axis"], t, "the value")
        new = self.b.names.new_axis(f, args["to"], old.size)
        if new in t.axes:
            return self.wrong(f, args["to"], f"the value has an axis {new.name} already: {shape(t.axes)}")
        only: list[Text] = []
        same = self.b.expressions.choose(f, args["same"]) if "same" in args else None
        until = self.b.expressions.choose(f, args["until"]) if "until" in args else None
        none = lambda n: n is None or isinstance(n, ast.Constant) and n.value is None
        if same and not none(same):
            only.append(concat("same ", self.b.names.axis(f, same), "(", old, ", ", new, ")"))
        if until and not none(until):
            limit: Text
            if isinstance(until, ast.Subscript) and isinstance(until.value, ast.Name):
                self.b.expressions.tensor(f, until.value)
                limit = concat(until.value.id, "[", self.b.names.axis(f, until.slice), "]")
            else:
                limit = self.b.names.axis(f, until)
            only.append(concat(new, " <= ", Mark(f.d.file, until, limit)))
        v = Tensor(tuple(new if a is old else a for a in t.axes))
        where = concat(" where ", join(" and ", only)) if only else ""
        return Expr(v, concat("rename(", x.text, ", ", old, " -> ", Mark(f.d.file, args["to"], new), where, ")"))

    def op_take(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, i, over = self.b.expressions.eval(f, args["x"]), self.b.expressions.eval(f, args["index"]), self.b.names.axis(f, args["over"])
        if UNKNOWN in (x.value, i.value):
            return NOTHING
        match x.value:
            case Tensor() as t:
                self.b.expressions.has(f, args["over"], t, "the table")
            case Stacked(axis=a, part=None) if a is not over:
                return self.wrong(f, args["over"], f"this is {what(x.value)}, so the axis has to be {a.name}")
            case Stacked(part=None):
                pass
            case v:
                return self.wrong(f, args["x"], f"a tensor or a Stack is needed here, but this is {what(v)}")
        if isinstance(i.value, Setting):
            n = self.b.expressions.number(f, args["index"], over, i.value.value)
            more: tuple[Axis, ...] = ()
            index: Text = str(n)
        else:
            ids, i = self.b.expressions.tensor(f, args["index"])
            more, index = ids.axes, i.text
        text = concat(x.inside(), "[", Mark(f.d.file, args["over"], over), "=", index, "]")
        if isinstance(x.value, Stacked):
            g = x.value.group
            return Expr(dataclasses.replace(g, more=(*more, *g.more)), text)
        return Expr(Tensor(tuple(dict.fromkeys((*more, *(a for a in x.value.axes if a is not over))))), text)

    def op_put(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        _, i, _, v = self.b.expressions.two(f, args["index"], args["value"])
        over = self.b.expressions.has(f, args["over"], t, "the table")
        return Expr(t, concat(x.inside(), "[", over, "=", i.text, " <- ", v.text, "]"))
