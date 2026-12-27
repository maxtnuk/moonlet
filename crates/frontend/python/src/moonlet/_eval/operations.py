"""The operations of `moonlet.ops`: which axes the result has, and how it is written."""

import ast
import dataclasses
import math
from types import FunctionType
from typing import Any

from .. import _native
from .._native import Row
from .._source import Param, Reported, how_to_import
from .._text import Axis, Mark, Text, UpTo, concat, join
from ..dtypes import DType
from .part import Part
from .values import NOTHING, UNKNOWN, Expr, Frame, Setting, Several, Stacked, Tensor, what

DECIMALS = frozenset(decimal for *_, decimal in _native.operations() if decimal)
"""The arguments that are numbers and not axes."""


class Operations(Part):
    def apply(self, f: Frame, node: ast.Call, fn: FunctionType, called: str) -> Expr:
        name = fn.__name__
        if line := _native.op_line(name):
            self.b.need(f, node, name, line)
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
        value = lambda k, n: (
            self.decimal(f, n, k, self.b.expressions.setting(f, n, k)) if k in DECIMALS else self.b.expressions.has(f, n, t, "the value")
        )
        options = [concat(k, "=", Mark(f.d.file, n, value(k, n))) for k, n in args.items()]
        return Expr(t, concat(name, "(", join(", ", [x.text, *options]), ")"))

    def number(self, n: Any) -> str | None:
        """How a number is written, or `None` if it is none, such as NaN."""
        try:
            return _native.decimal(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else None
        except OverflowError:  # an int that no float can hold
            return None

    def decimal(self, f: Frame, node: ast.AST, name: str, n: Any) -> str:
        text = self.number(n)
        if text is None or name == "eps" and not 0 <= n < math.inf:
            least = " that is at least 0" if name == "eps" else ""
            self.wrong(f, node, f"`{name}` has to be a number{least}, such as 1e-5, not {what(Setting(n))}")
            raise Reported
        return text

    def op_dot(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, a, y, b = self.b.expressions.two(f, args["a"], args["b"])
        over = self.b.expressions.choose(f, args["over"])
        nodes = over.elts if isinstance(over, (ast.Tuple, ast.List)) else [over]
        axes: list[Text] = []
        gone = []
        for n in nodes:
            gone.append(self.b.expressions.has(f, n, x, "the left side", args["a"]))
            self.b.expressions.has(f, n, y, "the right side", args["b"])
            axes.append(Mark(f.d.file, n, gone[-1]))
        if not axes:
            return self.wrong(f, over, "`dot` needs at least one axis to sum over", "for a product of matching entries write `*`")
        v = Tensor(tuple(z for z in dict.fromkeys(x.axes + y.axes) if z not in gone))
        return Expr(v, concat(a.inside("*["), " *[", join(", ", axes), "] ", b.inside()), "*[")

    def op_sum(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        over = self.b.expressions.has(f, args["over"], t, "the value")
        v = Tensor(tuple(a for a in t.axes if a is not over))
        return Expr(v, concat(f"{name}(", x.text, ", over=", Mark(f.d.file, args["over"], over), ")"))

    op_amax = op_sum

    def op_outer(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, a, y, b = self.b.expressions.two(f, args["a"], args["b"])
        return Expr(Tensor(tuple(dict.fromkeys(x.axes + y.axes))), concat("outer(", a.text, ", ", b.text, ")"))

    def op_position(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        a = self.b.names.axis(f, args["axis"])
        return Expr(Tensor((a,)), concat("position(", Mark(f.d.file, args["axis"], a), ")"))

    def extreme(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        """`maximum` or `minimum` of two tensors, or of a tensor and a number."""
        nodes = [args["a"], args["b"]]
        both = [self.b.expressions.eval(f, n) for n in nodes]
        if any(e.value is UNKNOWN for e in both):
            return NOTHING
        numbers = [isinstance(e.value, Setting) for e in both]
        if all(numbers):
            return self.wrong(f, node, f"`{name}` needs a tensor, but both are numbers", f"for numbers, Python has `{name[:3]}`")
        if not any(numbers):
            x, _, y, _ = self.b.expressions.two(f, *nodes)
            if x.apart(y):
                return self.b.expressions.apart(f, node, name, x, y)
            v = Tensor(tuple(dict.fromkeys(x.axes + y.axes)))
        else:
            v, _ = self.b.expressions.tensor(f, nodes[numbers.index(False)])
        text = [
            self.b.expressions.written(f, n, e.value.value).text if isinstance(e.value, Setting) else e.text
            for n, e in zip(nodes, both, strict=True)
        ]
        return Expr(v, concat(name, "(", join(", ", text), ")"))

    op_maximum = op_minimum = extreme

    def op_convert(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        to = self.b.expressions.choose(f, args["to"])
        head, along = (to.func, to.args) if isinstance(to, ast.Call) and not to.keywords else (to, [])
        v = self.b.expressions.eval(f, head).value
        if v is UNKNOWN:
            return NOTHING
        if not (isinstance(v, Setting) and isinstance(v.value, DType)) or len(along) > 1:
            return self.wrong(f, to, f"`to` has to be an element type, not `{ast.unparse(to)}`", how_to_import(ast.unparse(to)))
        axis = [concat("(", self.b.expressions.has(f, a, t, "the value"), ")") for a in along]
        return Expr(t, concat("convert(", x.text, ", to=", Mark(f.d.file, to, concat(v.value.name, *axis)), ")"))

    def op_topk(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        over = self.b.expressions.has(f, args["over"], t, "the value")
        k = self.b.expressions.setting(f, args["k"], "k")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            return self.wrong(f, args["k"], f"`k` has to be a number from 1, not `{k!r}`")
        to = self.b.names.new_axis(f, args["to"], k)
        v = Tensor(tuple(to if a is over else a for a in t.axes))
        new = Mark(f.d.file, args["to"], concat(to, f":{k}"))
        return Expr(Several((v, v)), concat("topk(", x.text, ", over=", over, ", k=", new, ")"))

    def op_rename(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        old = self.b.expressions.has(f, args["axis"], t, "the value")
        new = self.b.names.new_axis(f, args["to"], old.size)
        if new in t.axes:
            return self.has_already(f, args["to"], new, t.axes)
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
        self.b.names.renamed.setdefault(new, old)
        v = Tensor(tuple(new if a is old else a for a in t.axes))
        where = concat(" where ", join(" and ", only)) if only else ""
        return Expr(v, concat("rename(", x.text, ", ", old, " -> ", Mark(f.d.file, args["to"], new), where, ")"))

    def op_unflatten(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        old = self.b.expressions.has(f, args["axis"], t, "the value")
        if isinstance(old.size, UpTo):
            return self.bounded(f, args["axis"], old, "taken apart")
        names, sizes = self.sizes(f, args, "unflatten")
        known = math.prod(k for k in sizes if k is not ...)
        if old.size is not None and (old.size % known or (... not in sizes and old.size != known)):
            return self.wrong(f, args["sizes"], f"`{old.name}` has the size {old.size}, which is not the product of these sizes")
        rest = None if old.size is None else old.size // known
        new, written = self.new_axes(f, names, sizes, rest, t.axes)
        v = Tensor(tuple(b for a in t.axes for b in (new if a is old else [a])))
        return Expr(v, concat("unflatten(", x.text, ", ", old, " -> ", written, ")"))

    def op_cut(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        old = self.b.expressions.has(f, args["axis"], t, "the value")
        if isinstance(old.size, UpTo):
            return self.bounded(f, args["axis"], old, "cut")
        names, sizes = self.sizes(f, args, "cut")
        known = sum(k for k in sizes if k is not ...)
        if old.size is not None and (known >= old.size if ... in sizes else known != old.size):
            return self.wrong(f, args["sizes"], f"`{old.name}` has the size {old.size}, which is not the sum of these sizes")
        rest = None if old.size is None else old.size - known
        new, written = self.new_axes(f, names, sizes, rest, t.axes)
        parts = Several(tuple(Tensor(tuple(b if a is old else a for a in t.axes)) for b in new))
        return Expr(parts, concat("cut(", x.text, ", ", old, " -> ", written, ")"))

    def op_join(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        values, axes = (self.b.expressions.choose(f, args[k]) for k in ("values", "axes"))
        nodes, ends = (n.elts if isinstance(n, (ast.Tuple, ast.List)) else [n] for n in (values, axes))
        help = "write `join((near, far), (win, pick), to=at)`"
        if len(nodes) < 2:
            return self.wrong(f, values, "`join` needs at least two values", help)
        if len(ends) != len(nodes):
            return self.wrong(f, axes, f"`join` needs the axis of each of the {len(nodes)} values", help)
        all = [self.b.expressions.tensor(f, n) for n in nodes]
        old = [self.b.expressions.has(f, n, t, "the value") for n, (t, _) in zip(ends, all, strict=True)]
        others = [[a for a in t.axes if a is not b] for (t, _), b in zip(all, old, strict=True)]
        for n, b, these in zip(ends, old, others, strict=True):
            if isinstance(b.size, UpTo):
                return self.bounded(f, n, b, "joined with others")
            if set(these) != set(others[0]):
                k = others.index(these)
                one = Row("first", all[0][0].names(), [a.name for a in others[0] if a not in these])
                this = Row("this", all[k][0].names(), [a.name for a in these if a not in others[0]])
                message, rows = _native.instead("this value in `join`", one, this)
                return self.wrong(f, nodes[k], message, "joined values have the same axes beside those that are joined", shapes=rows)
        sizes = [a.size for a in old if isinstance(a.size, int)]
        new = self.made(f, args["to"], sum(sizes) if len(sizes) == len(old) else None, tuple(a for t, _ in all for a in t.axes))
        v = Tensor(tuple(new if a is old[0] else a for a in all[0][0].axes))
        marks: list[Text] = [Mark(f.d.file, n, a) for n, a in zip(ends, old, strict=True)]
        texts: list[Text] = [x.text for _, x in all]
        return Expr(v, concat("join(", join(", ", [*texts, *marks]), " -> ", Mark(f.d.file, args["to"], new), ")"))

    def sizes(self, f: Frame, args: dict[str, ast.expr], name: str) -> tuple[list[ast.expr], Any]:
        """The new axes of `to`, and as many `sizes`, of which one can be `...`."""
        to = self.b.expressions.choose(f, args["to"])
        names = to.elts if isinstance(to, (ast.Tuple, ast.List)) else [to]
        if len(names) < 2:
            self.wrong(f, to, f"`{name}` needs at least two new axes", "write `to=(head, hd), sizes=(4, ...)`")
            raise Reported
        sizes = self.b.expressions.setting(f, args["sizes"], "sizes")
        if not isinstance(sizes, (tuple, list)) or len(sizes) != len(names):
            self.wrong(f, args["sizes"], f"`sizes` has to have one entry for each of the {len(names)} new axes, not `{sizes!r}`")
            raise Reported
        for k in sizes:
            if k is not ... and (not isinstance(k, int) or isinstance(k, bool) or k < 1):
                self.wrong(f, args["sizes"], f"a size has to be a number from 1 or `...`, not `{k!r}`")
                raise Reported
        if sizes.count(...) > 1:
            self.wrong(f, args["sizes"], "only one size can be `...`")
            raise Reported
        return names, sizes

    def op_flatten(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        axes = self.b.expressions.choose(f, args["axes"])
        nodes = axes.elts if isinstance(axes, (ast.Tuple, ast.List)) else [axes]
        old = [self.b.expressions.has(f, n, t, "the value") for n in nodes]
        if len(set(old)) != len(old) or len(old) < 2:
            return self.wrong(f, axes, "`flatten` needs at least two axes, each once", "write `flatten(x, (head, hd), to=hidden)`")
        for n, a in zip(nodes, old, strict=True):
            if isinstance(a.size, UpTo):
                return self.bounded(f, n, a, "put together with others")
        sizes = [a.size for a in old if isinstance(a.size, int)]
        new = self.made(f, args["to"], math.prod(sizes) if len(sizes) == len(old) else None, t.axes)
        v = Tensor(tuple(new if a is old[0] else a for a in t.axes if a not in old[1:]))
        marks: list[Text] = [Mark(f.d.file, n, a) for n, a in zip(nodes, old, strict=True)]
        return Expr(v, concat("flatten(", x.text, ", ", join(", ", marks), " -> ", Mark(f.d.file, args["to"], new), ")"))

    def bounded(self, f: Frame, node: ast.AST, a: Axis, what: str) -> Expr:
        message = f"`{a.name}` cannot be {what}: its size is known only when the program starts"
        return self.wrong(f, node, message, f"use another axis, or give `build` a number for `{a.name}`")

    def has_already(self, f: Frame, node: ast.AST, a: Axis, axes: tuple[Axis, ...]) -> Expr:
        row = Row("value", Tensor(axes).names(), [a.name])
        return self.wrong(f, node, f"the value has an axis `{a.name}` already", shapes=[row])

    def made(self, f: Frame, node: ast.expr, size: int | None, others: tuple[Axis, ...]) -> Axis:
        """An axis of this size that a value gets, which must not be one of the others."""
        a = self.b.names.new_axis(f, node, size)
        if a in others:
            self.has_already(f, node, a, others)
            raise Reported
        if None not in (a.size, size) and a.size != size:
            self.wrong(f, node, f"`{a.name}` has the size {a.size}, but here it would have {size}")
            raise Reported
        return a

    def new_axes(self, f: Frame, names: list[ast.expr], sizes: Any, rest: int | None, others: tuple[Axis, ...]) -> tuple[list[Axis], Text]:
        """The axes that one is divided into, and how they are written: `head:4, hd`. `rest`: the size of the one with `...`."""
        new: list[Axis] = []
        written: list[Text] = []
        for n, k in zip(names, sizes, strict=True):
            a = self.made(f, n, rest if k is ... else k, (*others, *new))
            new.append(a)
            written.append(concat(Mark(f.d.file, n, a), "" if k is ... else f":{k}"))
        return new, join(", ", written)

    def op_window(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        t, x = self.b.expressions.tensor(f, args["x"])
        old = self.b.expressions.has(f, args["axis"], t, "the value")
        to = self.b.expressions.choose(f, args["to"])
        if not isinstance(to, (ast.Tuple, ast.List)) or len(to.elts) != 2:
            return self.wrong(f, to, "`window` makes two axes: that of the windows, and that of the entries of each", "write `to=(tok, k)`")
        first, second = to.elts
        k = self.whole(f, args, "size", 1, None)
        reach = {n: self.whole(f, args, n, least, least) for n, least in (("stride", 1), ("dilation", 1), ("before", 0), ("after", 0))}
        inner = self.made(f, second, k, t.axes)
        if not isinstance(inner.size, int):
            return self.wrong(f, second, f"`window` has to know how many entries `{inner.name}` has", "write `size=<number>`")
        if isinstance(first, ast.Name) and f.axes.get(first.id) is inner:
            return self.wrong(f, second, f"the entries of a window need an axis of their own, and `{inner.name}` is that of the windows")
        stride, dilation, before, after = reach.values()
        span = dilation * (inner.size - 1) + 1
        if isinstance(old.size, UpTo):
            out = self.b.names.new_axis(f, first, old.size)
            if out is not old or (stride, before, after) != (1, span - 1, 0):
                message = (
                    f"the size of `{old.name}` is known only when the program starts, so only windows that end at each entry are possible"
                )
                same = ast.unparse(args["axis"])
                help = f"write `to=({same}, {ast.unparse(second)})`, `before={span - 1}`, or give `build` a number for `{old.name}`"
                return self.wrong(f, args["axis"], message, help)
        else:
            count = None
            if old.size is not None:
                room = old.size + before + after - span
                if room < 0:
                    message = f"no window of {span} entries fits on `{old.name}`, which has {old.size} and {before + after} around them"
                    return self.wrong(f, args["axis"], message)
                count = room // stride + 1
            out = self.b.names.new_axis(f, first, count)
            if out is old and count != old.size:
                message = f"there are {count} windows on `{old.name}`, which has {old.size} entries"
                help = f"for as many windows as entries, without a stride, `before` and `after` have to be {span - 1} together. Or give the windows an axis of their own"
                return self.wrong(f, first, message, help)
            if out is not old:
                self.made(f, first, count, t.axes)
        size = "" if k is None else f":{k}"
        more = "".join(f", {n}={v}" for (n, v), usual in zip(reach.items(), (1, 1, 0, 0)) if v != usual)
        axes = concat(old, " -> ", Mark(f.d.file, first, out), ", ", Mark(f.d.file, second, concat(inner, size)), more)
        return Expr(
            Tensor(tuple(b for a in t.axes for b in ((out, inner) if a is old else (a,)))), concat("window(", x.text, ", ", axes, ")")
        )

    def whole(self, f: Frame, args: dict[str, ast.expr], name: str, least: int, usual: Any) -> Any:
        """A number from `least` on, or `usual` if it is left out."""
        if name not in args:
            return usual
        n = self.b.expressions.setting(f, args[name], name)
        if n is None and usual is None:
            return None
        if not isinstance(n, int) or isinstance(n, bool) or n < least:
            self.wrong(f, args[name], f"`{name}` has to be a number from {least}, not `{n!r}`")
            raise Reported
        return n

    def table(self, f: Frame, args: dict[str, ast.expr], t: Tensor, index: Any, name: str) -> Axis:
        """The axis `over` of the table `t`."""
        over = self.b.names.axis(f, args["over"])
        help = []
        if over not in t.axes and isinstance(index, Tensor) and over in index.axes:
            rest = "".join(f", {ast.unparse(args[k])}" for k in ("value",) if k in args)
            help = [
                f"the table comes first: write `{name}({ast.unparse(args['index'])}, {ast.unparse(args['x'])}{rest}, over={over.name})`"
            ]
        return self.b.expressions.has(f, args["over"], t, "the table", help=help)

    def op_take(self, f: Frame, node: ast.Call, args: dict[str, ast.expr], name: str) -> Expr:
        x, i, over = self.b.expressions.eval(f, args["x"]), self.b.expressions.eval(f, args["index"]), self.b.names.axis(f, args["over"])
        if UNKNOWN in (x.value, i.value):
            return NOTHING
        match x.value:
            case Tensor() as t:
                self.table(f, args, t, i.value, name)
            case Stacked(axis=a, part=None) if a is not over:
                return self.wrong(f, args["over"], f"this is {what(x.value)}, so the axis has to be `{a.name}`")
            case Stacked(part=None):
                pass
            case v:
                return self.wrong(f, args["x"], f"a tensor or a `Stack` is needed here, but this is {what(v)}")
        if isinstance(i.value, Setting):
            if isinstance(x.value, Tensor) and isinstance(over.size, UpTo):
                return self.bounded(f, args["over"], over, "read at one entry")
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
        ids, i, _, v = self.b.expressions.two(f, args["index"], args["value"])
        over = self.table(f, args, t, ids, name)
        return Expr(t, concat(x.inside(), "[", over, "=", i.text, " <- ", v.text, "]"))
