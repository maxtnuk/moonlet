"""How a model is divided over devices, and the plan that follows from it."""

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from warnings import warn

from . import _native, _new_python  # noqa: F401
from ._given import Caller, Entry, Given, one_line, spaced
from ._text import Gathered, Model, Plan
from .errors import ModelError, PlanWarning, Problem, at_the_call, near
from .topology import Topology

__all__ = ["Placement"]

type Lines = Mapping[str, str | Sequence[str]]
"""The lines of a placement: before the colon, and after it."""


@dataclass(frozen=True, init=False, repr=False)
class Placement:
    """A model, the devices, and which axis is divided over which level. `print` shows it as in a file `.place.moonlet`.

        Placement(model, cluster, {"node": "tok", "chip": "ffn"})

    A key is what stands before the colon in a line of a placement, and the value what stands after it: `{"node,chip": "ffn"}`,
    `{"a -> chip": "h"}`. A line without a colon is cut after its arrow: `{"k ->": "whole"}`. Several lines with the same key are a list:
    `{"chip": ["head", "ffn"]}`. What no line names is not divided.

    The topology and the lines can also be a text: a `Path` is a file, a `str` is the text itself.

    It is compared with the model and the devices at once, and a name that does not exist raises `ModelError`. Whether every step
    of the model can read its pieces is found by `compile`."""

    model: Model
    topology: Topology
    _given: Given
    _lines: dict[str, tuple[str, ...]] | None = field(compare=False)
    _shapes: dict[str, str] = field(compare=False)

    @at_the_call
    def __init__(
        self, model: Model, topology: Topology | str | os.PathLike[str], lines: Lines | str | os.PathLike[str] | None = None, /
    ) -> None:
        if not isinstance(model, Model):
            raise TypeError(f"the first argument has to be a model that build made, not {model!r}")
        topology = Topology.of(topology).complete()
        if lines is None or isinstance(lines, Mapping):
            own = rows(lines or {})
            given = written(model.name, own)
        else:
            own, given = None, Given.of(lines, "placement")
        shapes, in_model, in_placement = _native.fit(model.text, topology.text, given.text)
        if shapes is None:
            raise ModelError([*map(model.problem, in_model), *map(given.problem, in_placement)])
        for name, value in (("model", model), ("topology", topology), ("_given", given), ("_lines", own), ("_shapes", dict(shapes))):
            object.__setattr__(self, name, value)

    @at_the_call
    def __or__(self, lines: Lines) -> Placement:
        """The same with other lines, as `|` of two dictionaries: for a key that is in both, the new lines count. An empty list takes
        the lines of a key away."""
        if not isinstance(lines, Mapping):
            return NotImplemented
        if self._lines is None:
            raise TypeError("the lines of this placement are a text, and only those of a dictionary can be replaced")
        return Placement(self.model, self.topology, self._lines | rows(lines))

    @at_the_call
    def on(self, topology: Topology | str | os.PathLike[str]) -> Placement:
        """The same lines on other devices."""
        return Placement(self.model, topology, self._given.text if self._lines is None else self._lines)

    @at_the_call
    def compile(self, *, compare: bool = True) -> Plan:
        """Makes a program for all devices, divided as this placement says.

        What cannot be computed like this raises `ModelError`: at the Python code, with the lines of the placement that divide it.

        The result is compared with the model, without running it. If it computes something else, that is a mistake of the
        compiler and raises `RuntimeError`; if that cannot be told, there is a warning. `compare=False` leaves this out."""
        model, devices, placed = self.model, self.topology._given, self._given
        text, in_model, on_devices, in_placement, gathers, names = _native.compile(model.text, devices.text, placed.text, compare)
        at_code = [replace(model.problem(p), divided=tuple(filter(None, map(placed.divides, p.divided)))) for p in in_model]
        problems = (*at_code, *map(devices.problem, on_devices), *map(placed.problem, in_placement))
        if text is None:
            raise ModelError(p for p in problems if not p.warning)
        warn_of(problems)
        noted = tuple(Gathered.of(g, placed.line, model.note(g, placed.line)) for g in gathers)
        return Plan(text, problems, noted, model.name, tuple(names), placed.text)

    def shape(self, input: str) -> str:
        """What a device has of an input of the model, such as `{hidden:4, ffn:16/chip}`: 16 entries, divided over the chips. A weight in a
        group is called `p.up`. If the layers are divided too, it is what a device has of one of them."""
        if input not in self._shapes:
            same = [name for name in self._shapes if name.rpartition(".")[2] == input]
            help = (f"did you mean {' or '.join(same)}?",) if same else near(input, self._shapes)
            also = "".join(f" ({h})" for h in help)
            raise ValueError(f"{self.model.name} has no input {input}{also}. It has {', '.join(self._shapes)}")
        return self._shapes[input]

    @property
    def text(self) -> str:
        return self._given.text

    def save(self, path: str | os.PathLike[str]) -> None:
        self._given.save(path)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        if self._lines is None:
            lines = repr(self.text)
        else:
            lines = repr({key: all[0] if len(all) == 1 else [*all] for key, all in self._lines.items()})
        return f"Placement({self.model!r}, {self.topology!r}, {lines})"


def warn_of(problems: Iterable[Problem]) -> None:
    """A Python warning for each, at the line of the user."""
    here = Caller.here()
    for p in problems:
        # Python says the line of the call itself
        elsewhere = p.place and not (here and (p.place.file, p.place.line) == (here.file, here.at[0]))
        lines = [
            p.message,
            f"  in {p.place}" if elsewhere else "",
            p.place.mark().rstrip("\n") if p.place else "",
            *(f"  help: {h}" for h in p.help),
        ]
        warn("\n".join(filter(None, lines)), PlanWarning, skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))


def rows(lines: Lines) -> dict[str, tuple[str, ...]]:
    """The lines of every key, which is always spaced in the same way so that `|` finds it."""
    all: dict[str, tuple[str, ...]] = {}
    for written, value in lines.items():
        key = spaced(written)
        if key in all:
            raise ValueError(f"the key {key!r} is there twice. Write a list: {{{key!r}: [..., ...]}}")
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, (list, tuple)) or any(not isinstance(v, str) for v in values):
            raise TypeError(f"the value of {key!r} has to be a str, or a list with one for each line, not {value!r}")
        all[key] = tuple(map(one_line, values))
    return all


def written(function: str, lines: dict[str, tuple[str, ...]]) -> Given:
    text, entries = [f"place {function} on G:"], [None]
    for key, all in lines.items():
        before = f"  {one_line(key)}{' ' if key.endswith('->') else ': '}"
        for value in all:
            text.append(before + value)
            shown = f'"{key}": "{value}"'
            entries.append(Entry(shown, ((3, len(key), 2), (len(before) + 1, len(value), len(key) + 6)), key, value))
    return Given("\n".join(text) + "\n", "<placement>", tuple(entries), Caller.here())
