"""Groups of weights: their values, and how their classes are written."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._source import Class, Def, Group, Layers, Reported, Shape, Type
from .._text import Axis, Mark, Rows, Section, Text, concat, join
from .part import Part
from .values import Stacked, Tensor, Weights

if TYPE_CHECKING:
    from .builder import Builder


@dataclass(frozen=True)
class Written:
    """A class in the text. It uses the names of the axes of its first use."""

    name: str
    axes: dict[str, Axis]
    rows: tuple[tuple[Text, ...], ...]
    section: Section


class Groups(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.read: dict[str, dict[str, set[str]]] = {}
        """Which weights with `| None` were read: class, path, names."""
        self.groups: dict[Class, Written] = {}
        self.places: dict[str, Class] = {}
        """The class of every group in the inputs, by path."""

    def make(self, t: Type, axes: Mapping[str, Axis | None], more: tuple[Axis, ...], path: str) -> Tensor | Weights | Stacked:
        """The value that a type describes."""

        def get(names: tuple[str, ...]) -> tuple[Axis, ...]:
            return tuple(a for n in names if (a := axes[n]))

        match t:
            case Shape():
                return Tensor(tuple(dict.fromkeys((*get(t.names), *more))))
            case Group():
                return Weights(t.cls, get(t.names), more, path)
            case Layers():
                return Stacked(get((t.axis,))[0], Weights(t.group.cls, get(t.group.names), more, path))

    def write_type(self, t: Type, axes: Mapping[str, Axis | None]) -> Text:
        match t:
            case Shape():
                return concat("{", join(", ", [a for n in t.names if (a := axes[n])]), "}")
            case Layers():
                return concat(self.write_type(t.group, axes), " over ", axes[t.axis] or t.axis)
        here = {n: a for n, m in zip(t.cls.axes, t.names, strict=True) if (a := axes[m])}
        if t.cls not in self.groups:
            c, name = t.cls, self.b.unique(t.cls.name)
            read = {n for path, r in self.read.items() if self.places[path] is c for n in r.get(c.name, ())}
            weights = [(n, w) for n, w in c.weights.items() if not w.optional or n in read]
            rows = tuple((Mark(c.file, w.node, n), Mark(c.file, w.node, self.write_type(w.type, here))) for n, w in weights)
            # groups come after what they contain
            self.groups[c] = Written(name, here, rows, Section(Mark(c.file, c.node, f"params {name}:"), (Rows(" : ", rows),)))
        g = self.groups[t.cls]
        other = [concat(g.axes[n], "=", a) for n, a in here.items() if g.axes[n] is not a]
        return concat(g.name, "(", join(", ", other), ")") if other else g.name

    def optional(self, d: Def) -> None:
        """Finds every group in the inputs, and checks that all of one class have the same weights."""
        seen: dict[Class, tuple[str, set[str]]] = {}

        def walk(t: Type, path: str, above: tuple[Class, ...]) -> None:
            if isinstance(t, Layers):
                t = t.group
            if not isinstance(t, Group):
                return
            c = t.cls
            if c in above:
                self.b.report(c.file, c.node, f"{c.name} contains itself")
                raise Reported
            self.places[path] = c
            read = self.read.get(path, {}).get(c.name, set())
            other, all = seen.setdefault(c, (path, read))
            for n in sorted(read ^ all):
                a, b = (path, other) if n in read else (other, path)
                self.b.report(
                    c.file,
                    c.weights[n].node,
                    f"the model reads {n} in {a}, but not in {b}, so {c.name} would have two meanings",
                    "write two classes",
                )
            for n, w in c.weights.items():
                if not w.optional or n in read:
                    walk(w.type, f"{path}.{n}", (*above, c))

        for p in d.params:
            if p.type:
                walk(p.type, p.name, ())
