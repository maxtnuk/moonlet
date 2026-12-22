"""Groups of weights: their values, and how their classes are written."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from .._source import Class, Def, File, Group, Layers, Reported, Shape, Type
from .._text import Axis, Mark, Text, join
from .part import Part
from .values import Stacked, Tensor, Weights

if TYPE_CHECKING:
    from .builder import Builder


class Groups(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.read: dict[str, dict[str, set[str]]] = {}
        """Which weights with `| None` were read: class, path, names."""
        self.groups: dict[Class, tuple[str, dict[str, Axis], list[Text]]] = {}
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

    def write_type(self, t: Type, axes: Mapping[str, Axis | None], file: File) -> Text:
        match t:
            case Shape():
                return "{", *join([(a,) for n in t.names if (a := axes[n])], ", "), "}"
            case Layers():
                return *self.write_type(t.group, axes, file), " over ", axes[t.axis] or t.axis
        here = {n: a for n, m in zip(t.cls.axes, t.names, strict=True) if (a := axes[m])}
        if t.cls not in self.groups:
            name = self.b.unique(t.cls.name)
            lines: list[Text] = []
            self.groups[t.cls] = (name, here, lines)
            weights = {
                n: w
                for n, w in t.cls.weights.items()
                if not w.optional or any(n in r.get(t.cls.name, ()) for p, r in self.read.items() if self.places[p] is t.cls)
            }
            width = max(map(len, weights), default=0)
            for n, w in weights.items():
                lines.append((Mark(t.cls.file, w.node, (f"{n:{width}} : ", *self.write_type(w.type, here, t.cls.file))),))
            # groups come after what they contain
            self.groups[t.cls] = self.groups.pop(t.cls)
        name, first, _ = self.groups[t.cls]
        other = [f"{first[n].name}={a.name}" for n, a in here.items() if first[n] is not a]
        return (name + (f"({', '.join(other)})" if other else ""),)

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
