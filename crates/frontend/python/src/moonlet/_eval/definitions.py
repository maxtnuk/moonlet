"""Operations that a model defines with `moonlet.ops.op`: what they are, and calling them.

What a definition means is asked of Rust. `heads` has its line.
"""

import ast
from typing import TYPE_CHECKING, Any

from .. import _native
from .._source import Param, Reported
from .._tensor import Operation
from .._text import Axis, Mark, Text, concat, join
from .part import Part
from .values import Expr, Frame, Several, Tensor, shape

if TYPE_CHECKING:
    from .builder import Builder

LARGEST = 1 << 53
"""From here on, not every whole number is one in the text."""


class Definitions(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.known: dict[Operation, tuple[_native.Definition, list[Param]] | None] = {}
        """`None` for a definition with a mistake."""

    def call(self, f: Frame, node: ast.Call, op: Operation, called: str) -> Expr:
        if op not in self.known:
            self.known[op] = None
            self.known[op] = self.b.heads.read(op)
        if (known := self.known[op]) is None:
            raise Reported
        d, params = known
        name = op.head.__name__
        args = self.b.calls.match(f, node, called, params)
        self.b.need(f, node, name, d.line)
        operands = [self.b.expressions.tensor(f, args[n]) for n in d.operands]
        types = [t for t, _ in operands]
        options: list[Text] = []
        named: list[Axis] = []
        for key, kind, having in d.arguments:
            n = args.get(key, node)
            match kind:
                case "axis":
                    a = self.b.names.axis(f, n)
                    for i in having:
                        self.b.expressions.has(f, n, types[i], "the value" if len(types) == 1 else d.operands[i])
                    text: Text = a
                case "new axis":
                    a = self.new_axis(f, n, key, types)
                    text = concat(a, f":{a.size}")
                case _:
                    default = next(p.default for p in params if p.name == key)
                    v = self.b.expressions.setting(f, n, key) if key in args or not default else default[0]
                    text = self.b.operations.decimal(f, n, key, v) if kind == "decimal" else self.whole(f, n, key, v)
            if kind in ("axis", "new axis"):
                named.append(a)
            options.append(concat(key, "=", Mark(f.d.file, n, text)))
        results = self.results(f, node, d, types, named)
        text = concat(name, "(", join(", ", [*(e.text for _, e in operands), *options]), ")")
        return Expr(results[0] if len(results) == 1 else Several(results), text)

    def new_axis(self, f: Frame, node: ast.expr, key: str, types: list[Tensor]) -> Axis:
        pair = self.b.expressions.choose(f, node)
        if not isinstance(pair, ast.Tuple) or len(pair.elts) != 2:
            self.wrong(f, node, f"`{key}` has to be a new axis and its size, not `{ast.unparse(pair)}`", f"write `{key}=(best, 2)`")
            raise Reported
        axis, size = pair.elts
        n = self.b.expressions.setting(f, size, f"the size of `{key}`")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            self.wrong(f, size, f"a size has to be a number from 1, not `{n!r}`")
            raise Reported
        there = next((t.axes for t in types if isinstance(axis, ast.Name) and f.axes.get(axis.id) in t.axes), types[0].axes)
        return self.b.operations.made(f, axis, n, there)

    def whole(self, f: Frame, node: ast.AST, key: str, n: Any) -> str:
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n < LARGEST:
            self.wrong(f, node, f"`{key}` has to be a whole number that is at least 0, not `{n!r}`")
            raise Reported
        return str(n)

    def results(self, f: Frame, node: ast.Call, d: _native.Definition, types: list[Tensor], named: list[Axis]) -> tuple[Tensor, ...]:
        say = lambda a: (a.name, a.size if isinstance(a.size, int) else None)
        found, wrong = _native.results(d.line, [[say(a) for a in t.axes] for t in types], [say(a) for a in named])
        if wrong:
            self.wrong(f, node, wrong, *(f"`{n}` is `{shape(t.axes)}`" for n, t in zip(d.operands, types, strict=True)))
            raise Reported
        # in one build, no two axes have the same name
        axes = {a.name: a for a in [*(a for t in types for a in t.axes), *named]}
        return tuple(Tensor(tuple(axes[n] for n in r)) for r in found)
