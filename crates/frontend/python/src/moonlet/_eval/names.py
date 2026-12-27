"""Names and axes: what they stand for in a function."""

import ast
import builtins
from collections.abc import Callable, Iterable
from types import ModuleType
from typing import TYPE_CHECKING, Any

from .._source import ADVICE, Reported, made
from .._text import Axis, UpTo
from ..errors import near
from . import twice
from .part import Part
from .settings import fixed
from .values import Expr, Frame, Setting, Value

if TYPE_CHECKING:
    from .builder import Builder


class Names(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.made: dict[str, Axis] = {}
        """Axes that came from rename, topk and the like."""
        self.given: dict[str, Axis] = {}
        """Axes of the inputs of the model."""
        self.renamed: dict[Axis, Axis] = {}
        """The axes that a `rename` made, and the axis that each was before."""

    def find(self, f: Frame, node: ast.Name) -> Value:
        name = node.id
        if name in f.d.locals:
            if name in f.values:
                return f.values[name]
            help = f"`{name}` is assigned somewhere in `{f.d.node.name}`, so in Python it is a local name in all of the function"
            return self.wrong(f, node, f"`{name}` has no value here", help).value
        if name in f.axes:
            size = f"for its size, add an input `{name}_size: int`, and call `build(…, {name}_size=…)`"
            help = "axes go where an operation asks for one: `over=`, `axis=`, `to=`"
            return self.wrong(f, node, f"`{name}` is an axis, not a value", help, size).value
        for place in (f.d.names, f.d.fn.__globals__, vars(builtins)):
            if name in place:
                if place is f.d.fn.__globals__ and not f.d.file.imports.allows(name, place[name]):
                    return self.wrong(f, node, f"`{name}` comes from an import that a program did", ADVICE).value
                return self.outside(f, node, name, place[name])
        return self.missing(f, node).value

    def known(self, f: Frame, name: str) -> bool:
        return any(name in place for place in (f.d.locals, f.axes, f.d.names, f.d.fn.__globals__, vars(builtins)))

    def missing(self, f: Frame, node: ast.Name, help: Callable[[str, Iterable[str]], tuple[str, ...]] = near) -> Expr:
        # a function that calls itself never ends
        all = [*f.values, *f.axes, *f.d.names, *(f.d.fn.__globals__.keys() - {f.d.node.name})]
        return self.wrong(f, node, f"there is no `{node.id}`", *help(node.id, all))

    def outside(self, f: Frame, node: ast.AST, name: str, v: Any) -> Value:
        if isinstance(v, ModuleType) and made(v):
            return self.wrong(f, node, f"the module `{name}` was made by a program", ADVICE).value
        if fixed(v) or type(v).__name__ == "builtin_function_or_method" or isinstance(v, type):
            return Setting(v)
        if type(v).__name__ == "TypeVar":
            return self.wrong(f, node, f"`{name}` is an axis of another function", f"add it to the brackets after `{f.d.node.name}`").value
        return self.wrong(
            f,
            node,
            f"`{name}` comes from outside of `{f.d.node.name}` and can change: it is a `{type(v).__name__}`",
            "pass it as an argument, or make it a frozen dataclass or a tuple",
        ).value

    def axis(self, f: Frame, node: ast.expr) -> Axis:
        """An axis that exists."""
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) > 1 and all(isinstance(n, ast.Name) for n in node.elts):
            text = "x"
            for n in node.elts:
                text = f"sum({text}, over={ast.unparse(n)})"
            self.wrong(f, node, f"one axis is needed here, not {len(node.elts)}", f"only `dot` takes several. A sum over them is `{text}`")
            raise Reported
        if not isinstance(node, ast.Name):
            self.wrong(f, node, "an axis is needed here", "axes are the names in brackets after the name of the function")
            raise Reported
        if node.id not in f.axes:
            self.wrong(
                f,
                node,
                f"there is no axis `{node.id}` in `{f.d.node.name}`",
                *(near(node.id, f.axes) or (f"axes stand in brackets: `def {f.d.node.name}[{', '.join([*f.axes, node.id])}](…)`",)),
            )
            raise Reported
        a = f.axes[node.id]
        if a is None:
            self.wrong(
                f,
                node,
                f"the axis `{node.id}` is in no input of `{f.d.node.name}`, and nothing has made it yet",
                *(twice.unmade(f, node) or [f"give it to a value first, as in `rename(x, <axis>, to={node.id})`"]),
            )
            raise Reported
        return a

    def new_axis(self, f: Frame, node: ast.expr, size: int | UpTo | None) -> Axis:
        """The axis that a value gets, which is a new one if this function has not made it yet."""
        if isinstance(node, ast.Name) and node.id in f.axes and f.axes[node.id] is None:
            base, name, n = node.id, node.id, 2
            here = {a.name for a in f.around} | {a.name for a in f.axes.values() if a}
            while name in here or name in self.given or (name in self.made and self.made[name].size != size):
                name, n = f"{base}_{n}", n + 1
            f.axes[base] = self.made.setdefault(name, Axis(name, size))
        return self.axis(f, node)
