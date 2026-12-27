"""Loops over layers, which stay loops in the text."""

import ast
from types import FunctionType

from .._source import Reported, names_of
from .._text import Mark, Renamed, concat, join
from ..errors import codes
from .part import Part
from .settings import OPS
from .values import UNKNOWN, Expr, Frame, Setting, Stacked, Tensor, axes_of


class Loops(Part):
    def layers(self, f: Frame, s: ast.For, stack: Stacked, names: list[ast.Name]) -> None:
        """`for q in p.layers: x = block(x, q, …)`"""
        shape_of_it = "`x = block(x, p, …)`, with what goes from layer to layer first"
        match s.body, names:
            case [ast.Assign(targets=[target], value=ast.Call() as call)], [var] if not isinstance(s.target, ast.Tuple):
                carried = [n.id for n in names_of(target) or []]
            case _, [_] if not isinstance(s.target, ast.Tuple):
                self.wrong(
                    f,
                    s.body[1] if len(s.body) > 1 else s.body[0],
                    "a loop over layers has to be one call of a function",
                    f"put the lines in a function, and write {shape_of_it}",
                    f"or write out the layers: `for i in range(len({ast.unparse(s.iter)})):`",
                )
                raise Reported
            case _:
                self.wrong(
                    f,
                    s.target,
                    "a loop over layers gives one group of weights each time",
                    f"for the number of the layer, write `for i in range(len({ast.unparse(s.iter)})):`",
                )
                raise Reported
        if var.id in carried:
            self.wrong(f, var, f"`{var.id}` is the layer, and also what goes from layer to layer", "give one of them another name")
            raise Reported
        c = self.b.expressions.eval(f, call.func).value
        if c is UNKNOWN:
            raise Reported
        if not isinstance(c, Setting) or not isinstance(c.value, FunctionType) or c.value in OPS.values():
            self.wrong(f, call, "a loop over layers has to call a model function", f"write a function, and {shape_of_it}")
            raise Reported
        d = self.b.calls.function(f, call, c.value)
        args = self.b.calls.match(f, call, d.node.name, d.params)
        if not d.good:
            raise Reported
        inputs = [p for p in d.params if p.type]
        if [n.id if isinstance(n := args.get(p.name), ast.Name) else None for p in inputs[: len(carried)]] != carried or len(
            set(carried)
        ) < len(carried):
            self.wrong(
                f,
                call,
                f"{codes(carried)} goes from layer to layer, so `{d.node.name}` has to get it first and return it",
                f"write {shape_of_it}",
            )
            raise Reported
        given: dict[str, tuple[Expr, ast.expr]] = {}
        path = self.b.expressions.eval(f, s.iter)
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
                    f"{codes(sorted(used & set(carried)))} changes from layer to layer, so it can only be one of the first arguments",
                    f"compute this inside `{d.node.name}`",
                )
                raise Reported
            f.values[var.id] = stack.group
            e = self.b.expressions.eval(f, n)
            if var.id in used:
                root = n
                while isinstance(root, ast.Attribute):
                    root = root.value
                if not isinstance(root, ast.Name):
                    self.wrong(
                        f,
                        n,
                        f"in a loop over layers, a function can get `{var.id}` or a part of it, but nothing computed from it",
                        f"compute this inside `{d.node.name}`",
                    )
                    raise Reported
                parts = ast.unparse(n)[len(var.id) :]
                e = Expr(e.value, Mark(f.d.file, n, concat(path.text, parts)))
            elif not isinstance(e.value, Setting) and stack.axis in axes_of(e.value):
                self.wrong(
                    f,
                    n,
                    f"every layer would only get its own part of this, because it has the axis `{stack.axis.name}`",
                    f"give another name to the axis, or write `for i in range(len({ast.unparse(s.iter)})):`",
                )
                raise Reported
            given[p.name] = (e, n)
        if stack.part and stack.part[0] >= stack.part[1]:
            r = None
        elif (r := self.b.functions.enter(f, call, d, given)) is None:
            raise Reported
        f.values.pop(var.id, None)
        if before is not None:
            f.values[var.id] = UNKNOWN
        if r is None:
            return
        ref, results = r
        if len(results) != len(carried):
            self.wrong(
                f,
                call,
                f"`{d.node.name}` returns {len(results)} value{'s' * (len(results) != 1)}, but {len(carried)} go from layer to layer",
            )
            raise Reported
        for p, v in zip(inputs, results):
            want, said = given[p.name][0].value, f"what `{d.node.name}` returns for the next layer"
            if isinstance(want, Tensor) and not self.b.expressions.fits(f, s.body[0], want, v, said, ("got", "returned")):
                raise Reported
        texts = [given[p.name][0].text for p in inputs]
        start, rest = texts[: len(carried)], texts[len(carried) :]
        values = join(", " if len(carried) == 1 else " ; ", [join(", ", t) for t in (start, rest) if t])
        part = "" if whole or stack.part is None else f"[{stack.part[0]}..{stack.part[1] - 1}]"
        left = join(", ", [Mark(f.d.file, n, n.id) for n in names_of(target) or []])
        over = Mark(f.d.file, s.iter, concat(stack.axis, part))
        self.b.lines.write(f, s.body[0], concat(left, " = repeat ", ref, " over ", over, " (", values, Renamed(ref), ")"))
