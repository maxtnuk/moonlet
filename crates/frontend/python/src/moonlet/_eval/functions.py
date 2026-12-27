"""Evaluating a function for its inputs, and finding the function of the text that is the same."""

import ast
from typing import TYPE_CHECKING

from .. import _native
from .._native import Row
from .._source import Def, Group, Layers, Param, Reported, Shape, is_text
from .._text import Axis, Call, Function, Mark, Text, below, concat, join, key
from .part import Part
from .settings import fixed
from .values import UNKNOWN, Expr, Frame, Setting, Stacked, Tensor, Unknown, Value, Weights, axes_of, what

if TYPE_CHECKING:
    from .builder import Builder

MAX_CALLS = 48

_, USUAL = _native.dtypes()
"""The element type of an input that says none."""


class Functions(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.functions: dict[tuple, Function] = {}
        """The functions of the text, by what they say."""

    def enter(self, f: Frame, node: ast.AST, d: Def, given: dict[str, tuple[Expr, ast.expr]]) -> tuple[Call, tuple[Tensor, ...]] | None:
        """How to call the function with these inputs, and its results. `None`, or `Reported` is raised, after a mistake."""
        name = d.node.name
        up: Frame | None = f
        while up:
            if up.d is d:
                self.wrong(f, node, f"`{name}` calls itself", "a model function cannot do that. For layers, write a `for` loop")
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
                        f"the default of `{p.name}` can change: it is a `{type(p.default[0]).__name__}`",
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
                        f"the input `{p.name}` of `{name}` gets {what(v)}, but has no type for it",
                        f"write `{p.name}: {{…}}` or `{p.name}: <class based on Params>` in the head of `{name}`",
                    )
                    bad = True
                case _:
                    self.wrong(f, n, f"the input `{p.name}` of `{name}` should be `{ast.unparse(p.type.node)}`, but is {what(v)}")  # ty: ignore[missing-union-attribute]
                    bad = True
        if not any(p.type for p in d.params):
            self.wrong(
                f, node, f"`{name}` gets no tensors, so it cannot be a function of the model", "compute settings before calling `Model`"
            )
            bad = True
        if bad:
            return None
        axes = self.b.binding.bind(f, node, d, values)
        for p in d.params:
            self.same_dtype(f, given[p.name][1] if p.name in given else node, name, p, values[p.name], axes)
        around: set[Axis] = set()
        for v in values.values():
            around |= axes_of(v)
        g = Frame(d, axes, values, ((name, f.d.file.place(node)), *f.calls), around, f)
        return self.run(g, node, f)

    def same_dtype(self, f: Frame, node: ast.AST, name: str, p: Param, v: Value, axes: dict[str, Axis | None]) -> None:
        """Weights have to have the element type that the function says. For tensors, the text says it."""
        match p.type, v:
            case (Group(stored=s), Weights() as w) | (Layers(group=Group(stored=s)), Stacked(group=w)) if s:
                say = lambda e: f"{e[0]}({e[1].name})" if e[1] else e[0]
                want, found = self.b.groups.stored(s, axes), w.stored or (USUAL, None)
                if want != found:
                    self.wrong(
                        f,
                        node,
                        f"the input `{p.name}` of `{name}` should be weights of `{say(want)}`, but they are `{say(found)}`",
                        "write the element type where the weights come into the model, or leave it out here",
                    )
                    raise Reported

    def run(self, g: Frame, node: ast.AST, f: Frame | None) -> tuple[Call, tuple[Tensor, ...]] | None:
        """Evaluates the body, and finds the function in the text that is the same, or adds it."""
        before, self.b.stack = self.b.stack, g.calls
        count = len(self.b.problems)
        d = g.d
        # the body can give the names of the inputs to other values
        values = dict(g.values)
        try:
            if not self.b.lines.block(g, d.node.body[1:] if is_text(d.node.body[0]) else d.node.body):
                self.b.report(d.file, d.node, f"`{d.node.name}` ends without `return`", "with these settings, no `return` is reached")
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
                        f"the result of `{d.node.name}` has the axis `{lost[0].name}`, which only exists inside it",
                        "sum over it, or rename it to an axis of the inputs",
                        shapes=[Row("result", v.names(), [a.name for a in lost])],
                    )
                    return None
            if f is None:
                # only now it is known which weights are read
                self.b.groups.optional(d)
            inputs, tail = self.head(g, values, first=f is None)
        except Reported:
            return None
        finally:
            self.b.stack = before
        k, axes = key(*inputs, tail, *g.lines)
        full = (d.fn.__code__, id(d), k)
        if full not in self.functions:
            name = self.b.name if f is None else self.b.unique(d.node.name)
            used = {a.name for a in axes} | below(*g.lines)
            self.functions[full] = Function(name, inputs, tail, tuple(g.lines), axes, used)
        return Call(self.functions[full], axes), results  # ty: ignore[invalid-explicit-return]

    def head(self, g: Frame, values: dict[str, Value], first: bool) -> tuple[tuple[Text, ...], Text]:
        """The inputs, and the shape of the result. Types of inputs are needed in the first function, and where there is an element type."""
        d = g.d
        inputs: list[Text] = []
        for p in d.params:
            if p.type:
                text: Text = p.name
                if first:
                    text = concat(p.name, " : ", self.b.groups.write_type(p.type, g.axes))
                elif isinstance(p.type, Shape) and p.type.stored and isinstance(v := values[p.name], Tensor):
                    text = concat(p.name, " : ", self.b.groups.write_value(p.type, v, g.axes))
                inputs.append(Mark(d.file, p.node, text))
        out: list[Text] = []
        for t in d.returns or []:
            for n in t.axes:
                self.b.names.axis(g, n)
            out.append(Mark(d.file, t.node, self.b.groups.write_type(t, g.axes)))
        closed = out and not any(t.open for t in d.returns or [])
        # an element type says something, also where the shape is open, and so does the order of another result of the model
        ordered = first and any(not t.open for t in d.returns or [])
        if (ordered or any(t.stored for t in d.returns or [])) and len(g.results or ()) == len(out):
            closed = True
            both = zip(d.returns or [], out, g.results or (), strict=True)
            out = [
                Mark(d.file, t.node, self.b.groups.write_value(t, v, g.axes)) if t.open and isinstance(v, Tensor) else o for t, o, v in both
            ]
        return tuple(inputs), concat(" -> ", join(", ", out), ":") if closed else ":"
