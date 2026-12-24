"""What the axes of a function are in a call."""

import ast

from .._source import Def, Group, Layers, Param, Reported, Shape
from .._text import Axis
from .part import Part
from .values import Frame, Stacked, Tensor, Value, Weights, shape


class Binding(Part):
    def bind(self, f: Frame, node: ast.AST, d: Def, values: dict[str, Value]) -> dict[str, Axis | None]:
        """For `norm(h, p.scale)` with `h: {tok, ffn}`, `p.scale: {ffn}` and `def norm[hidden](x: {hidden, ...}, w: {hidden})`: `hidden` is `ffn`.

        Weights decide first, because the axes of a class have an order. Then what is left of a shape, if it is only one
        axis. Then axes that have the same name here and there."""
        axes: dict[str, Axis | None] = dict.fromkeys(d.axes)
        name = d.node.name
        mentioned: dict[str, None] = {}

        def say(p: Param, message: str, *help: str) -> Reported:
            arg = next((k.value for k in node.keywords if k.arg == p.name), None) if isinstance(node, ast.Call) else None
            self.wrong(f, arg or node, message, *help)
            return Reported()

        def put(p: Param, n: str, a: Axis) -> None:
            if axes[n] not in (None, a):
                raise say(p, f"the axis {n} of {name} would be both {axes[n].name} and {a.name}")  # ty: ignore[missing-union-attribute]
            axes[n] = a

        shapes: list[tuple[Param, Shape, Tensor]] = []
        for p in d.params:
            match p.type, values[p.name]:
                case Shape() as t, Tensor() as v:
                    shapes.append((p, t, v))
                    mentioned |= dict.fromkeys(t.names)
                case (Group() as t, Weights() as v) | (Layers(group=t), Stacked(group=v)):
                    if isinstance(p.type, Layers):
                        put(p, p.type.axis, values[p.name].axis)  # ty: ignore[missing-union-attribute]
                    if t.cls is not v.cls:
                        raise say(p, f"the input {p.name} of {name} should be {t.cls.name}, but is {v.cls.name}")
                    for n, a in zip(t.names, v.axes, strict=True):
                        put(p, n, a)
        changed = True
        by_name = False
        while changed or not by_name:
            by_name, changed = not changed, False
            for p, t, v in shapes:
                here = [axes[n] for n in t.names if axes[n]]
                rest, left = [n for n in t.names if not axes[n]], [a for a in v.axes if a not in here]
                if (
                    len(set(here)) < len(here)
                    or any(a not in v.axes for a in here)
                    or len(rest) > len(left)
                    or (not t.open and len(rest) < len(left))
                ):
                    also = ", ".join(f"{n} is {axes[n].name} here" for n in t.names if axes[n] and axes[n].name != n)  # ty: ignore[missing-union-attribute]
                    raise say(
                        p,
                        f"the input {p.name} of {name} should be {ast.unparse(t.node)}, but is {shape(v.axes)}",
                        *([also] if also else []),
                    )
                if not t.open and len(rest) == 1:
                    axes[rest[0]], changed = left[0], True
                elif by_name:
                    for n in rest:
                        same = f.axes.get(n)
                        if same and same in left:
                            axes[n], changed = same, True
        for p, t, v in shapes:
            if missing := [n for n in t.names if not axes[n]]:
                free = [a.name for a in v.axes if a not in axes.values()]
                raise say(
                    p,
                    f"which of {', '.join(free)} is {' and which is '.join(missing)} in {name}?",
                    f"give the axes the same names here and in {name}",
                )
        # a function that has two names means two axes: x[a] * y[b] is not x[a] * y[a]
        seen: dict[Axis, str] = {}
        for n, bound in axes.items():
            if bound and bound in seen:
                self.wrong(
                    f, node, f"the axes {seen[bound]} and {n} of {name} would both be {bound.name}", "rename one of them before the call"
                )
                raise Reported
            if bound:
                seen[bound] = n
        for p, t, v in shapes:
            for also_here in v.axes:
                n = seen.get(also_here, "")
                if n and n not in t.names:
                    raise say(
                        p,
                        f"the input {p.name} of {name} has the axis {also_here.name} too, which is {n} in {name}, but is not in {ast.unparse(t.node)}",
                        f"write {n} there, or rename the axis before the call",
                    )
        return axes
