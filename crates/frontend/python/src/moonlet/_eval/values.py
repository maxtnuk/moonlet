"""What names and formulas stand for while a model is evaluated. Tensors have only axes."""

from dataclasses import dataclass, field
from typing import Any

from .._source import Class, Def
from .._text import Axis, Text, concat
from ..errors import Place


@dataclass(frozen=True)
class Setting:
    """Known now: a number, a text, a configuration, a function."""

    value: Any


@dataclass(frozen=True)
class Tensor:
    axes: tuple[Axis, ...]

    def apart(self, other: Tensor) -> bool:
        """Whether neither has all axes of the other."""
        return not (set(self.axes) <= set(other.axes) or set(other.axes) <= set(self.axes))

    def one_side(self, name: str, right: Tensor) -> str:
        """What is wrong if they are not the same."""
        return f"`{name}` needs one side to have all axes of the other. Left is `{shape(self.axes)}`, right is `{shape(right.axes)}`"


@dataclass(frozen=True)
class Weights:
    cls: Class
    axes: tuple[Axis, ...]
    """The axis of the model for each axis of the class."""
    more: tuple[Axis, ...]
    """Axes that every tensor in it has besides, after a take with a tensor."""
    path: str
    """Where it is in the inputs of the model."""
    stored: tuple[str, Axis | None] | None = None
    """The element type of those that do not say their own, if one was written for all: its name and the axis with a shared scale."""


@dataclass(frozen=True)
class Stacked:
    axis: Axis
    group: Weights
    part: tuple[int, int] | None = None
    """The first layer, and the one after the last: `(1, 3)` for `p.layers[1:3]`. Only between `for … in` and `:`."""


@dataclass(frozen=True)
class Several:
    """The results of a function."""

    values: tuple[Tensor | Unknown, ...]


@dataclass(frozen=True)
class Unknown:
    """The value of something with a mistake, which is in the list already."""


type Value = Setting | Tensor | Weights | Stacked | Several | Unknown


UNKNOWN = Unknown()


@dataclass(frozen=True)
class Expr:
    value: Value
    text: Text = ""
    kind: str = ""
    """`+`, `*` or `*[`, if that is the outermost operator."""

    def inside(self, *kinds: str) -> Text:
        return self.text if self.kind in ("", *kinds) else concat("(", self.text, ")")


NOTHING = Expr(UNKNOWN)


@dataclass(eq=False)
class Frame:
    """A function that is being evaluated."""

    d: Def
    axes: dict[str, Axis | None]
    """`None`: nothing has made this axis yet."""
    values: dict[str, Value]
    calls: tuple[tuple[str, Place | None], ...]
    around: set[Axis]
    """The axes of everything that came in."""
    above: Frame | None = None
    lines: list[Text] = field(default_factory=list)
    results: tuple[Value, ...] | None = None


def shape(axes: tuple[Axis, ...]) -> str:
    return "{" + ", ".join(a.name for a in axes) + "}"


def what(v: Value) -> str:
    match v:
        case Tensor():
            return f"a tensor `{shape(v.axes)}`"
        case Weights():
            return f"the weights `{v.cls.name}`"
        case Stacked():
            return f"a stack of `{v.group.cls.name}`, one for each `{v.axis.name}`"
        case Several():
            return f"{len(v.values)} values"
        case Setting():
            s = repr(v.value)
            return s if len(s) < 40 else f"a {type(v.value).__name__}"
    return "unknown"


def axes_of(v: Value) -> set[Axis]:
    match v:
        case Tensor():
            return set(v.axes)
        case Weights():
            return {*v.axes, *v.more}
        case Stacked():
            return {v.axis, *axes_of(v.group)}
    return set()
