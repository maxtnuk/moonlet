"""Evaluating a function for its inputs, and finding the function of the text that is the same."""

import ast
from typing import TYPE_CHECKING

from .._source import Def, Group, Layers, Reported, Shape, is_text
from .._text import Axis, Call, Function, Mark, Text, below, join, key
from .part import Part
from .settings import fixed
from .values import UNKNOWN, Expr, Frame, Setting, Stacked, Tensor, Unknown, Value, Weights, axes_of, shape, what

if TYPE_CHECKING:
    from .builder import Builder

MAX_CALLS = 48


class Functions(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.functions: dict[tuple, Function] = {}
        """Those of the text, by what they say."""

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
                    self.b.report(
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
        axes = self.b.binding.bind(f, node, d, values)
        around: set[Axis] = set()
        for v in values.values():
            around |= axes_of(v)
        g = Frame(d, axes, values, ((name, f.d.file.place(node)), *f.calls), around, f)
        return self.run(g, node, f)

    def run(self, g: Frame, node: ast.AST, f: Frame | None) -> tuple[Call, tuple[Tensor, ...]] | None:
        """Evaluates the body, and finds the function in the text that is the same, or adds it."""
        before, self.b.stack = self.b.stack, g.calls
        count = len(self.b.problems)
        d = g.d
        try:
            if not self.b.lines.block(g, d.node.body[1:] if is_text(d.node.body[0]) else d.node.body):
                self.b.report(d.file, d.node, f"{d.node.name} ends without return", "with these settings, no return is reached")
                return None
            results = g.results or ()
            if UNKNOWN in results or len(self.b.problems) > count:
                return None
            for v in results:
                assert isinstance(v, Tensor)
                if f and (lost := [a for a in v.axes if a not in g.around]):
                    self.b.report(
                        d.file,
                        d.node,
                        f"the result of {d.node.name} has the axis {lost[0].name}, which only exists inside it: {shape(v.axes)}",
                        "sum over it, or rename it to an axis of the inputs",
                    )
                    return None
            if f is None:
                # only now it is known which weights are read
                self.b.groups.optional(d)
            inputs, tail = self.head(g, first=f is None)
        except Reported:
            return None
        finally:
            self.b.stack = before
        k, axes = key([*inputs, tail, *g.lines])
        full = (d.fn.__code__, id(d), k)
        if full not in self.functions:
            used = {a.name for a in axes}
            for t in g.lines:
                used |= below(t)
            self.functions[full] = Function(self.b.name if f is None else self.b.unique(d.node.name), inputs, tail, g.lines, axes, used)
        return Call(self.functions[full], tuple(axes)), results  # ty: ignore[invalid-explicit-return]

    def head(self, g: Frame, first: bool) -> tuple[list[Text], Text]:
        """The inputs, and the shape of the result. Types of inputs are only needed in the first function."""
        d = g.d
        inputs: list[Text] = []
        for p in d.params:
            if p.type:
                ty = (" : ", *self.b.groups.write_type(p.type, g.axes, d.file)) if first else ()
                inputs.append((Mark(d.file, p.node, (p.name, *ty)),))
        out: list[Text] = []
        for t in d.returns or []:
            for n in t.node.elts if isinstance(t.node, ast.Set) else []:
                if isinstance(n, ast.Name):
                    self.b.names.axis(g, n)
            out.append((Mark(d.file, t.node, self.b.groups.write_type(t, g.axes, d.file)),))
        closed = out and not any(t.open for t in d.returns or [])
        return inputs, (*((" -> ", *join(out, ", ")) if closed else ()), ":")
