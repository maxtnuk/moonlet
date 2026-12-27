"""The first function, and the finished text."""

from collections.abc import Mapping
from types import FunctionType
from typing import Any

from .. import _native
from .._source import Def, Layers, Shape, how_to_import
from .._text import Axis, Document, Hanging, Mark, Rows, Section, Text, UpTo, axes_in, concat, join
from .._words import codes, near
from ..dtypes import DType
from ..errors import ModelError, Problem
from .groups import USUAL, WHOLE
from .part import Part
from .settings import fixed
from .values import Frame, Setting, Value

FLOATS = [n for n in _native.dtypes()[0] if n not in WHOLE]


class Program(Part):
    def model(
        self, model: Any, sizes: Mapping[str, int | UpTo] | None, settings: dict[str, Any], default_dtype: object
    ) -> tuple[str, Document]:
        if not isinstance(model, FunctionType):
            wrapped = getattr(model, "__wrapped__", None)
            help = (
                (f"it is wrapped around `{wrapped.__qualname__}`. Give `Model` that function",)
                if isinstance(wrapped, FunctionType)
                else ("write it with `def`",)
            )
            raise ModelError([Problem(f"`Model` needs a function, not `{model!r}`", help=help)])
        d = self.b.calls.function(None, None, model)
        if not d.good:
            raise ModelError(self.b.problems)
        self.b.stack = ()
        name = d.node.name
        self.b.name = self.b.unique(name)
        used = {
            n
            for p in d.params
            if p.type
            for n in ([*p.type.names] if not isinstance(p.type, Layers) else [p.type.axis, *p.type.group.names])
        }
        if not isinstance(sizes, Mapping):
            # `sizes={"tok": 4}`, if that is no input of the function
            by_name = {} if any(p.name == "sizes" for p in d.params) else settings.pop("sizes", {})
            given = settings | (dict(by_name) if isinstance(by_name, Mapping) else {})
            if default_dtype != DType(USUAL):
                given["default_dtype"] = default_dtype
            raise ModelError([no_sizes(name, sizes, [n for n in d.axes if n in used], given)])
        if isinstance(default_dtype, DType) and default_dtype.name in FLOATS:
            self.b.groups.default = default_dtype.name
        else:
            self.b.problems.append(no_default(default_dtype))
        for n, size in sizes.items():
            if n not in d.axes:
                self.b.problems.append(Problem(f"`{name}` has no axis `{n}`", d.file.place(d.node), near(n, d.axes)))
            elif n not in used:
                self.b.report(
                    d.file,
                    d.axes[n],
                    f"`{n}` is in no input of `{name}`, so it can get no size",
                    f"leave `{n}` out of the sizes in `Model`. It has the size of what it is made of",
                )
            elif not number(size.max if isinstance(size, UpTo) else size):
                help = () if isinstance(size, (int, UpTo)) else ("if it differs from run to run, write `UpTo(<the largest size>)`",)
                self.b.report(d.file, d.axes[n], f"the size of `{n}` has to be a number from 1, not `{size!r}`", *help)
            else:
                self.b.names.given[n] = Axis(n, size)
        axes: dict[str, Axis | None] = {n: self.b.names.given.setdefault(n, Axis(n)) if n in used else None for n in d.axes}
        values: dict[str, Value] = {}
        for p in d.params:
            if p.type:
                if p.name in settings:
                    self.b.report(d.file, p.node, f"`{p.name}` is an input of the model, not a setting", "leave it out in `Model`")
                if isinstance(p.type, Shape) and p.type.open:
                    self.b.report(d.file, p.type.node, "the first function of a model has to name all axes: no `...` here")
                values[p.name] = self.b.groups.make(self.b.groups.with_default(p.type), axes, (), p.name)
            elif p.name == "default_dtype":
                self.b.report(
                    d.file,
                    p.node,
                    f"the setting `default_dtype` of `{name}` can get no value, because `Model` has an argument of this name",
                    "give the setting another name, such as `dtype`",
                )
            elif p.name in settings:
                values[p.name] = Setting(settings[p.name])
            elif p.default:
                if not fixed(p.default[0]):
                    self.b.report(
                        d.file,
                        p.node,
                        f"the default of `{p.name}` can change: it is a `{type(p.default[0]).__name__}`",
                        "use a tuple or a frozen dataclass",
                    )
                values[p.name] = Setting(p.default[0])
            else:
                self.b.report(
                    d.file,
                    p.node,
                    f"the setting `{p.name}` has no value",
                    f"write `Model({name}, …, {p.name}=…)`. If it is a tensor, it needs a shape: `{p.name}: {{…}}`",
                )
        for n in [n for n in settings if n not in {p.name for p in d.params}]:
            help = near(n, [p.name for p in d.params])
            if n == "dtype":
                name_of_type = next((v for v in FLOATS if settings[n] == DType(v)), "…")
                help = (f"write `default_dtype={name_of_type}` for the inputs and weights that say no element type",)
            self.b.problems.append(Problem(f"`{name}` has no input `{n}`", d.file.place(d.node), help))
        if not any(p.type for p in d.params):
            self.b.report(d.file, d.node, f"`{name}` has no tensors as inputs")
        if self.b.problems:
            raise ModelError(self.b.problems)
        g = Frame(d, axes, values, (), {a for a in axes.values() if a})
        r = self.b.functions.run(g, d.node, None)
        if self.b.problems or r is None:
            raise ModelError(self.b.problems)
        return self.finish(d, axes)

    def finish(self, d: Def, axes: dict[str, Axis | None]) -> tuple[str, Document]:
        groups, functions = self.b.groups.groups.values(), self.b.functions.functions.values()
        there = axes_in(*(c for g in groups for r in g.rows for c in r), *(t for f in functions for t in (*f.inputs, f.tail, *f.lines)))
        dims: list[Text] = []
        for n, a in axes.items():
            if a in there and n in self.b.names.given and self.b.names.given[n] is a:
                if a.size is None:
                    self.b.report(d.file, d.axes[n], f"the axis `{n}` has no size", f"write `Model({d.node.name}, {{{n!r}: …}})`")
                dims.append(Mark(d.file, d.axes[n], f"{n}:..{a.size.max}" if isinstance(a.size, UpTo) else f"{n}:{a.size}"))
        if self.b.problems:
            raise ModelError(self.b.problems)
        first = [concat("dim ", join(", ", dims))] if dims else []
        ops = [Rows("", tuple((line,) for _, line in sorted(self.b.op_lines.items())))] if self.b.op_lines else []
        heads = [Hanging(f"{f.name}(", f.inputs, concat(")", f.tail)) for f in functions]
        bodies = [Section(h, f.lines) for h, f in zip(heads, functions, strict=True)]
        return self.b.name, Document((*first, *ops, *(g.section for g in groups), *bodies))


def no_sizes(name: str, given: object, axes: list[str], settings: Mapping[str, Any]) -> Problem:
    """`Model(layer, tok=4)` → write `Model(layer, {"tok": 4, "h": …})`"""
    sizes = ", ".join(f'"{n}": {repr(settings[n]) if n in settings else "…"}' for n in axes)
    others = "".join(f", {k}={v.name if isinstance(v, DType) else repr(v)}" for k, v in settings.items() if k not in axes)
    instead = "" if given is None else f", not `{given!r}`"
    return Problem(f"`Model` needs the sizes of the axes in a dictionary{instead}", help=(f"write `Model({name}, {{{sizes}}}{others})`",))


def no_default(given: object) -> Problem:
    if not isinstance(given, DType):
        return Problem(f"`default_dtype` has to be an element type, not `{given!r}`", help=(how_to_import(repr(given)),))
    message = f"`default_dtype` cannot be `{given.name}`. It has to be one of {codes(FLOATS)}, because it is also for the weights"
    return Problem(message, help=(f"write `{given.name}` at each input that has it, as in `x: {{…}} @ {given.name}`",))


def number(n: object) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1
