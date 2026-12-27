"""A compiled model, and the texts besides the model that it is made from."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from .. import _native
from .._given import Given
from .._hardware import Hardware, given, origin
from .._values import Value, array, joined
from ..errors import ModelError, Place, Problem, at_the_call, no_instruction, shown
from ..running import Running
from .answer import Answer
from .program import Model


@dataclass(frozen=True)
class Gathered:
    """A value that every device gets all of, along some axes, because a step cannot read its pieces.

    The placement does not say so, and `str` says it in a sentence."""

    value: str
    """As the program with one computation in each line calls it."""
    axes: tuple[str, ...]
    levels: tuple[str, ...]
    """The levels over which it is gathered, in this order."""
    received: int
    """The bytes that one device gets from others."""
    held: int
    """The bytes that it has of the value after that."""
    at_most: bool
    """A size is known only when the program starts, so these are the most that it can be."""
    repeated: bool
    """Every layer of a `repeat` does this."""
    line: str | None
    """What to write in the placement to say the same: `"x ->": "whole"` for a dictionary, and `x → whole` for a text. `None` if no line
    can say it."""
    less: str | None
    """What to write instead so that a device receives fewer bytes, and nothing else in the plan changes: `"x -> chip": "tok"`. `None` if that
    is not known. `str` says how many bytes."""
    note: Problem = field(repr=False)
    """The same in words, at the step that needs it."""

    @staticmethod
    def of(g: _native.Gathered, written: Callable[[str, str], str], note: Problem) -> Gathered:
        line, less = (written(*words) if words else None for words in (g.line, g.less))
        return Gathered(g.value, tuple(g.axes), tuple(g.levels), g.received, g.held, g.at_most, g.repeated, line, less, note)

    def __str__(self) -> str:
        return str(self.note)


@dataclass(frozen=True, repr=False)
class Plan:
    """A program for all devices: a plan. `print` shows what each of them has, computes and sends. That is for people, and can change with every
    version: a program reads `text`."""

    text: str = field(repr=False)
    warnings: tuple[Problem, ...] = ()
    """What is probably a mistake in the model or the placement."""
    gathers: tuple[Gathered, ...] = ()
    """What is gathered in the middle of the program, although the placement does not say so."""
    _name: str = field(default="plan", repr=False, compare=False)
    """The name of the model."""
    _names: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)
    """The inputs that the model and the plan call differently: `("p.gate", "p_gate")`."""

    _placement: str | None = field(default=None, repr=False, compare=False)
    """The text of the placement, if the plan was compiled here."""

    def __str__(self) -> str:
        # the first line of each: `warnings` and `gathers` have the code with it
        notes = [str(note).splitlines()[0] for note in (*self.warnings, *self.gathers)]
        return "\n".join([_native.summary(self.text, list(self._names)), *notes])

    def __repr__(self) -> str:
        said = _native.steps(self.text)
        return f"<Plan: {said}>" if said else "<Plan>"

    @staticmethod
    @at_the_call
    def of(what: str | os.PathLike[str]) -> Plan:
        """A plan that is written as a text, such as a file that somebody changed by hand. A `Path` is a file, a `str` is the text itself.
        Only a file has to end with a newline: one without it may have lost its end.

        A line that breaks a rule raises `ModelError`, with the name of the rule. That it keeps the rules does not say that it computes
        what you want: `same` does. The inputs are called as in the text, `p_gate` and not `p.gate`."""
        given = Given.of(what, "plan")
        if isinstance(what, str) and not given.text.endswith("\n"):
            given = replace(given, text=f"{given.text}\n")
        if found := _native.check(given.text):
            raise ModelError(replace(given.problem(p), help=no_instruction(p.unknown)) if p.unknown else given.problem(p) for p in found)
        return Plan(given.text, _name=shown(given.name) if given.name != "<plan>" else "plan")

    @at_the_call
    def same(self, model: Model) -> Answer:
        """Whether this plan computes what the model says, for all inputs. Nothing is run, and rounding is not looked at.

            assert Plan.of(Path("changed.system.moonlet")).same(model)

        `Placement.compile` has already done this with its result, so it is for a plan that was changed. It can be divided in any way."""
        if not isinstance(model, Model):
            advice = ". Two plans compute the same if each is the same as one model" if isinstance(model, Plan) else ""
            raise TypeError(f"same needs a model that build made, not a {type(model).__name__}{advice}")
        kind, notes, at, why = _native.same(self.text, model.text, model.name)
        problems = tuple(map(model.problem, why))
        if kind is None:
            raise ModelError(problems)
        return Answer(kind, (), problems, (*notes, *self._line(at)))

    def _line(self, at: str | None) -> Iterator[str]:
        """Where the instruction `chip:m3` is in the text."""
        for number, line in enumerate(self.text.splitlines(), 1):
            if at and line.strip().startswith(f"{at}: "):
                yield f"{at} is in line {number} of {self._name if self._name.endswith('.moonlet') else 'the plan'}"
                return

    def follow(self, recording: str | os.PathLike[str], *, inputs: Mapping[str, Value] | str | os.PathLike[str] | None = None) -> Answer:
        """Whether a PyTorch program did what this plan says. `recording` is the folder that `moonlet.torch.Recorder` wrote, or the `Recorder` itself. All
        ranks must have closed theirs.

            assert plan.follow("run", inputs={"x": x, "gate": gate})

        `inputs` are the whole inputs, as for `start`, or a folder with a file `<name>.npy` for each. Without them, nobody has looked whether
        a rank has the right piece of a weight: that is then a condition, and the answer is false. The recording needs `cells=True` for it.

        PyTorch is not needed here. A folder without a recording raises `ValueError`."""
        given = [(name, array(name, x)) for name, x in inputs.items()] if isinstance(inputs, Mapping) else inputs
        kind, first, conditions, found, advice, notes = _native.follow(self.text, os.fspath(recording), given, list(self._names))
        problems = tuple(Problem(text, _source(place), ranks=tuple(ranks)) for ranks, place, text in found)
        return Answer(kind, tuple(conditions), problems, tuple(notes), tuple(advice), first)

    def show(self, path: str | os.PathLike[str], *, hardware: Hardware | os.PathLike[str] | None = None) -> None:
        """Writes a page that shows what every device has, and when it does what. A browser opens it. `moonlet.view.show` puts several plans on
        one page.

        With `hardware`, a bar is as long as the time that `moonlet.cost.estimate` gives for its line, and else only the order is known. A
        `Path` is a file with the constants. The inputs are on the devices already.

        If the plan cannot be drawn, because it is too long for example, or a line has no time, this raises `ValueError`."""
        draw({self._name: self}, path, hardware)

    @at_the_call
    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes the text to a file, for `Plan.of`. If the file has something else already, such as a plan that somebody changed by hand, it
        stays as it is, and this raises `FileExistsError`. `overwrite=True` replaces it."""
        path = Path(path)
        # a pipe or a device such as /dev/stdout has nothing to lose, and reading it could wait forever
        if not overwrite and path.is_file():
            there = path.read_bytes()
            if there == self.text.encode():
                return
            # git can change the line ends. And a file is empty for a moment when several processes save the same plan
            if there and there.replace(b"\r\n", b"\n") != self.text.encode():
                raise FileExistsError(str(_other_content(path)))
        # the same bytes on every system
        path.write_text(self.text, encoding="utf-8", newline="\n")

    def start(
        self,
        first: Mapping[str, Value] | None = None,
        /,
        *,
        carry: Mapping[str, str] | None = None,
        limit: float = 30,
        device_programs: Mapping[str, str | os.PathLike[str]] | None = None,
        **more: Value,
    ) -> Running:
        """Starts a process on this computer for each device, which computes on the CPU if `device_programs` does not say otherwise. They wait for `Running.run`.

            with plan.start(weights, kc=zeros, vc=zeros) as p:
                for t, x in enumerate(tokens):
                    y = p.run(x=x, slot=[t])

        The inputs that are given here stay on the devices, and every run has them, such as weights. A result `kc.new` stays there
        too, and is the input `kc` of the next run. If the names are others, `carry` says all such pairs, as in `{"k": "kc"}` for the
        result `k` and the input `kc`; `{}` is none. These inputs need a first value here.

        `device_programs` has the program to start for a kind of device, as in `{"chip": "./my-device"}`. It is the option
        `--device-program` of `moonlet run`. If it cannot compute an instruction, this raises
        `RuntimeError`, or the first run does if the instruction has an axis that is `UpTo`.

        `limit` is how many seconds the devices may take to start. What is wrong with the inputs is found before that, and raises
        `ValueError` or `TypeError`."""
        return Running(self.text, joined(first, more), carry, limit, device_programs, self._names)


def _other_content(path: Path) -> Problem:
    message = f"`{path}` is there already, and is not this plan. Somebody may have changed it by hand"
    help = f"read it with `Plan.of(Path({str(path)!r}))`, save this plan under another name, or replace the file with `overwrite=True`"
    return Problem(message, help=(help,))


def _source(place: str) -> Place | None:
    """The place that `train.py:12` names."""
    file, _, line = place.rpartition(":")
    return Place(file, int(line), 0, 0, "") if file and line.isdecimal() else None


def page_file(path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    if path.suffix != ".html":
        raise ValueError(f"the name of a page has to end in .html, or a browser shows its text: {str(path)!r}")
    return path


def draw(plans: Mapping[str, Plan], path: str | os.PathLike[str], hardware: Hardware | os.PathLike[str] | None) -> None:
    """One page for several plans, by their names."""
    path = page_file(path)
    speeds = None if hardware is None else (origin(hardware), given(hardware).constants())
    # next to others, the page shows the lines that only this placement has
    texts = [(name, plan.text, plan._placement if len(plans) > 1 else None) for name, plan in plans.items()]
    path.write_text(_native.page(texts, speeds), encoding="utf-8", newline="\n")
