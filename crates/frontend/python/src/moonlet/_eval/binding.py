"""What the axes of a function are in a call."""

import ast
import re
from collections.abc import Mapping, Sequence

from .. import _native
from .._source import Def, Group, Layers, Param, Reported, Shape
from .._text import Axis
from ..errors import codes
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

        def say(p: Param, message: str, *help: str, shapes: Sequence[_native.Row] = ()) -> Reported:
            arg = next((k.value for k in node.keywords if k.arg == p.name), None) if isinstance(node, ast.Call) else None
            self.wrong(f, arg or node, message, *help, shapes=shapes)
            return Reported()

        def put(p: Param, n: str, a: Axis) -> None:
            if axes[n] not in (None, a):
                raise say(p, f"the axis `{n}` of `{name}` would be both `{axes[n].name}` and `{a.name}`")  # ty: ignore[missing-union-attribute]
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
                        raise say(p, f"the input `{p.name}` of `{name}` should be `{t.cls.name}`, but is `{v.cls.name}`")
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
                    message, rows, *help = unfit(p, t, v, name, axes, f.axes)
                    raise say(p, message, *help, shapes=rows)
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
                if len(missing) == 1:
                    message = (
                        f"`{name}` cannot tell which axis of `{p.name}` is `{missing[0]}`: `{p.name}` is `{shape(v.axes)}` here, "
                        f"and none of them is called `{missing[0]}`"
                    )
                else:
                    message = f"which of {codes(free)} is {codes(missing, ' and which is ')} in `{name}`?"
                raise say(p, message, *heads(f, d, p, v, axes))
        # a function that has two names means two axes: x[a] * y[b] is not x[a] * y[a]
        seen: dict[Axis, str] = {}
        for n, bound in axes.items():
            if bound and bound in seen:
                self.wrong(
                    f,
                    node,
                    f"the axes `{seen[bound]}` and `{n}` of `{name}` would both be `{bound.name}`",
                    "rename one of them before the call",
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
                        f"the input `{p.name}` of `{name}` has the axis `{also_here.name}` too, which is `{n}` in `{name}`, but is not in `{ast.unparse(t.node)}`",
                        f"write `{n}` there, or rename the axis before the call",
                    )
        return axes


def unfit(
    p: Param, t: Shape, v: Tensor, name: str, axes: Mapping[str, Axis | None], here: Mapping[str, Axis | None]
) -> tuple[str, list[_native.Row], *tuple[str, ...]]:
    """The message for an input whose axes are not those of its type, the two shapes, and help."""
    found = {n: a for n in t.names if (a := axes[n])}
    what = f"the input `{p.name}` of `{name}`"
    twice = [n for n, a in found.items() if list(found.values()).count(a) > 1]
    absent = [n for n, a in found.items() if a not in v.axes]
    left = [a for a in v.axes if a not in found.values()]
    # an axis with the same name here is most likely the one that is meant
    same = {n: a for n in t.names if not axes[n] and (a := here.get(n)) in left}
    rest = [n for n in t.names if not axes[n] and n not in same]
    left = [a.name for a in left if a not in same.values()]
    if len(rest) == len(left) or t.open and len(rest) < len(left):
        # each can be the one of the other shape, so none of them is known to be wrong
        rest, left = [], []
    missing, extra = twice or absent + rest, [] if t.open else left
    declared = _native.Row("declared", [*t.names, *(["..."] if t.open else [])], missing)
    given = _native.Row("given", v.names(), [found[twice[0]].name] if twice else extra)
    if twice:
        message, rows = f"{codes(twice, ' and ')} of {what} would both be `{found[twice[0]].name}`", [declared, given]
    else:
        message, rows = _native.instead(what, declared, given)
    also = ", ".join(f"`{n}` is `{a.name}` here" for n, a in found.items() if a.name != n)
    return message, rows, *([also] if also else [])


def heads(f: Frame, d: Def, p: Param, v: Tensor, axes: Mapping[str, Axis | None]) -> list[str]:
    """How to write the head of `d` so that every axis of `v` can be found.

    `def norm[last](x: {last, ...})` cannot say which axis of `{tok, hidden}` is `last`, and only the user knows it. So there is a head for each
    answer: `def norm[tok, last](x: {tok, last})` if it is `hidden`."""
    t = p.type
    assert isinstance(t, Shape)
    missing = [n for n in t.names if not axes[n]]
    if len(missing) > 1:
        return [f"in `{d.node.name}`, give all but one of these axes the names that they have here, so that only one axis is left"]
    (n,) = missing
    say = f"so that only one axis is left for `{n}`"
    here = {a: name for name, a in f.axes.items() if a}
    bound = {a: name for name, a in axes.items() if a}
    free = [a for a in v.axes if a not in bound]
    all = []
    for own in reversed(free):
        others = [a for a in v.axes if a != own and (a not in bound or bound[a] not in t.names)]
        new = [here.get(a, "") for a in others if a not in bound]
        # another `...` could stand for other axes, and a name that is taken already means something else
        several = sum(isinstance(q.type, Shape) and q.type.open for q in d.params) > 1
        if several or any(not name or name in d.axes or name in d.locals for name in new):
            return [f"name the other axes in `{d.node.name}` too, as they are called here, {say}"]
        order = [n if a == own else bound.get(a) or here[a] for a in v.axes]
        rest = [bound.get(a) or here[a] for a in others]
        params = ast.unparse(d.node.args).replace(written := ast.unparse(t.node), named(written, rest, order), 1)
        returns = f" -> {named(ast.unparse(d.node.returns), rest, order)}" if d.node.returns else ""
        kinds = ", ".join([*new, *map(ast.unparse, d.node.type_params)])
        all.append(f"if `{n}` is `{own.name}` here: `def {d.node.name}[{kinds}]({params}){returns}`")
    other = "axis" if len(free) == 2 else "axes"
    first, *rest = all
    # more than three would hide the question
    return [f"name the other {other} too, {say}. {first[0].upper() + first[1:]}", *(rest if len(all) < 4 else [])]


def named(shape: str, rest: list[str], order: list[str]) -> str:
    """`{last, ...} @ i32` → `{tok, last} @ i32`, if `rest` is `tok`"""

    def whole(m: re.Match[str]) -> str:
        names = [n for n in re.split(r",\s*", m[1]) if n != "..."] + rest
        return f"{{{', '.join(sorted(names, key=lambda n: order.index(n) if n in order else -1))}}}"

    return re.sub(r"\{([^{}]*\.\.\.[^{}]*)\}", whole, shape)
