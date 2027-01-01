"""Written in Rust, in `src/lib.rs`."""

import os
from collections.abc import Sequence
from typing import Literal, final

type Place = tuple[int, int, int]
"""Line, column and length in characters. The first two count from 1."""

type Words = str | tuple[str, str]
"""A part of a help. A pair is a line of a placement: `("k →", "whole")` or `("node,chip", "ffn")`."""

@final
class Row:
    """A shape in a message, with its wrong axes and what is wrong with them."""

    def __new__(
        cls,
        name: str,
        axes: Sequence[str],
        wrong: Sequence[str] | Sequence[int] = ...,
        note: str = ...,
        brackets: Sequence[str] = ...,
        after: str = ...,
    ) -> Row:
        """`wrong`: the names of axes, or their numbers from 0."""

    def __getnewargs__(self) -> tuple[str, list[str], list[int], str, list[str], str]: ...

def draw(shapes: Sequence[Row]) -> str:
    """The lines of the shapes under a message."""

def ranks(ranks: Sequence[int]) -> str:
    """The ranks before a message, such as `0 1` or `0 1 2 … 63`."""

def apart(what: str, left: Sequence[str], right: Sequence[str]) -> tuple[str, list[Row]]:
    """The message for two sides of `what` that do not match."""

def mismatch(what: str, want: Row, found: Row) -> tuple[str, list[Row]]:
    """The message for a value that has other axes than it should."""

def instead(what: str, want: Row, found: Row) -> tuple[str, list[Row]]:
    """The same if the wrong axes are marked already."""

@final
class Problem:
    @property
    def warning(self) -> bool: ...
    @property
    def message(self) -> str: ...
    @property
    def place(self) -> Place | None: ...
    @property
    def shapes(self) -> list[Row]:
        """The shapes that the message compares."""
    @property
    def help(self) -> list[list[Words]]: ...
    @property
    def calls(self) -> list[tuple[str, Place | None]]:
        """The calls that led here, innermost first: the function called, and where."""
    @property
    def divided(self) -> list[Place]:
        """If the mistake is in the model: the lines of the placement that divide what is computed there."""
    @property
    def unknown(self) -> str | None:
        """In a plan: what the line calls, if there is no such instruction and no other help."""

@final
class Gathered:
    @property
    def message(self) -> str: ...
    @property
    def place(self) -> Place | None:
        """The step that needs it, in the model."""
    @property
    def calls(self) -> list[tuple[str, Place | None]]:
        """As in `Problem`."""
    @property
    def value(self) -> str: ...
    @property
    def axes(self) -> list[str]: ...
    @property
    def levels(self) -> list[str]: ...
    @property
    def received(self) -> int: ...
    @property
    def held(self) -> int: ...
    @property
    def at_most(self) -> bool: ...
    @property
    def repeated(self) -> bool: ...
    @property
    def line(self) -> tuple[str, str] | None: ...
    @property
    def less(self) -> tuple[str, str] | None: ...
    @property
    def help(self) -> list[list[str | tuple[str, str]]]:
        """As in `Problem`."""

@final
class Definition:
    @property
    def line(self) -> str:
        """The `op` line."""
    @property
    def operands(self) -> list[str]: ...
    @property
    def arguments(self) -> list[tuple[str, str, list[int]]]:
        """What a call says by name: `axis`, `new axis`, `number` or `decimal`, in the order of the line, and the operands
        that must have the axis."""

type Array = tuple[str, list[int], bytes]
"""The format as `memoryview` calls it, the shape, and the bytes of the cells."""

@final
class Running:
    def __new__(
        cls,
        system: str,
        folder: str,
        program: str,
        before: list[str],
        others: dict[str, str | os.PathLike[str]],
        first: list[tuple[str, Array]],
        carry: list[tuple[str, str]] | None,
        timeout: float,
        names: list[tuple[str, str]],
    ) -> Running:
        """Starts the devices of a plan. `folder` does not exist yet, and is needed only until this returns. `program` is what
        starts Python, and `before` are its arguments up to those for `device`. `others` has another program for some kinds of
        devices. Without `carry`, the names say which results stay. `names` is what `compile` gives last."""
    @property
    def inputs(self) -> list[str]: ...
    @property
    def returns(self) -> list[str]: ...
    @property
    def processes(self) -> list[int]: ...
    def run(self, inputs: list[tuple[str, Array]]) -> list[tuple[str, list[int], bytearray]]: ...
    def read(self, input: str) -> tuple[str, list[int], bytearray]: ...
    def close(self) -> None:
        """Ends the devices. What another thread waits for fails then."""

def device(args: list[str]) -> int:
    """Is one device, with the arguments of `moonlet run`. Returns the exit code."""

def flatten(text: str) -> tuple[str | None, list[Problem]]:
    """Checks a logical program. Gives it with one computation in each line, or `None` if there are mistakes; and all
    mistakes or warnings."""

def canonical(text: str) -> tuple[str | None, list[Problem]]:
    """The same program in canonical form, or `None` if it cannot be read; and all mistakes."""

type Inputs = list[tuple[str, Array]] | str | os.PathLike[str] | None

def check(text: str) -> list[Problem]:
    """The rules that the text of a plan breaks, each with its line."""

def same(
    plan: str, model: str, function: str
) -> tuple[Literal["same", "different", "unclear"] | None, list[str], str | None, list[Problem]]:
    """Compares a plan with a function of a model, and runs nothing: `same`, `different` or `unclear`; the results that stay in pieces; the
    instruction that computes something else; and why, with a place in the model. If the model has mistakes, there is no answer, and they come
    last. A plan that breaks a rule raises `ValueError`."""

def follow(
    plan: str, folder: str, inputs: Inputs, names: list[tuple[str, str]]
) -> tuple[
    Literal["matches", "matches if", "looks equal", "different", "unclear"],
    str,
    list[str],
    list[tuple[list[int], str, str, list[Row], list[str]]],
    list[str],
    list[str],
]:
    """Compares the recording in a folder with a plan. Gives the kind of the answer, its first line, the conditions, and what was found: the ranks,
    the line of their source such as `layer.py:12`, the text, the shapes that it compares, and why it is so; how to repair it; and the notes. `names` is as for `Running`."""

def page(plans: list[tuple[str, str, str | None]], speeds: tuple[str, Constants] | None) -> str:
    """What `moonlet show --html` writes for plans of one model: what the page calls each, its text, and that of its placement if there are
    several. `speeds` are those for times on the page, and where they are from. A `ValueError` says why there is no page."""

def run_page(folder: str) -> str:
    """The page of a recording."""

def summary(plan: str, names: list[tuple[str, str]]) -> str:
    """What `print` says of a plan. `names` is as for `Running`."""

def steps(plan: str) -> str:
    """`2 chips, 4 steps`, or as much of it as is known."""

def topology(text: str) -> tuple[list[str], bool, Problem | None]:
    """The device and the levels, from the inside out, and whether it has `element` or `edge` lines; and what is wrong with it. If
    it has only a device, the list is empty and nothing is wrong."""

def joinable(text: str) -> tuple[list[str], list[tuple[str, int, list[list[int]]]]]:
    """What the numbers of a device count, such as `["node", "chip"]`; and all that an edge can join, with the devices first: the name, how
    many of its first numbers are those of groups, and the numbers of each. The topology has no mistakes."""

def fit(model: str, topology: str, placement: str) -> tuple[list[tuple[str, str]] | None, list[Problem], list[Problem]]:
    """Compares a placement with its model and its topology, and compiles nothing. Gives what a device has of every input, as in
    `("p.up", "{hidden:4, ffn:16/chip}")`, or `None` if there are mistakes; and the mistakes in the model and in the placement.
    The topology has none."""

def compile(
    model: str, topology: str, placement: str, compare: bool
) -> tuple[str | None, list[Problem], list[Problem], list[Problem], list[Gathered], list[tuple[str, str]]]:
    """Makes the text of a plan from the texts of a logical program, a topology and a placement, or `None` if there are
    mistakes. Then come the mistakes or warnings in each of the three. Those without a place that are about two of them
    stand with the placement; what the model computes and the placement does not fit stands with the model.
    Then comes what is gathered in the middle of the program, which the placement does not say, and last the inputs that the plan
    calls differently than the model, as in `("p.gate", "p_gate")`.
    With `compare`, the plan is compared with the model, and `RuntimeError` is raised if it computes something else."""

type Constants = tuple[float, float, dict[str, float], dict[str, float], float, dict[str, float], dict[str, float]]
"""Multiplications and bytes of memory in a second, the latency of links, the speeds of single instructions, the start of one, their steps, and
the bytes of the other memories in a second."""

def constants(text: str) -> Constants:
    """The constants of a file. What is wrong raises `ValueError`."""

def wrong_constants(constants: Constants) -> str | None:
    """What is wrong with the constants, or `None`."""

type Spans = list[tuple[int, list[int], float, float]]
"""The number of an instruction, the devices that run it together, and from when to when."""

type Lanes = tuple[float, float, float | None, list[tuple[int, float, str]], Spans, Spans]
"""In this order:

- the seconds of one line after the other, and overlapped
- the part of the communication that is hidden
- what is not hidden: the number of the instruction, for how long, and why
- when every line runs, one after the other, and overlapped"""

def estimate(
    plan: str, constants: Constants, loaded: bool
) -> tuple[list[tuple[str, list[int], str, float | None, str | None]], Lanes | None]:
    """For every instruction: where it is, the numbers of its rounds, its name, and its seconds or why there are none. If all have a time,
    then also when they run. With `loaded`, a `load` takes no time. A plan that cannot be counted raises `ValueError`."""

def operations() -> list[tuple[str, str | None, str | None, int, str | None]]:
    """The operations that a program can call by name: the name, the argument for the axis to work along, the one for
    the axis that replaces it, the number of results, and the argument that is a number."""

def op_line(name: str) -> str | None:
    """The `op` line of an operation, or `None` if every program can call it without one."""

def is_another(name: str) -> bool:
    """Whether the name is that of a function of other libraries, and no misspelling of an operation."""

def formulas() -> list[tuple[str, str, str | None]]:
    """What to write for functions of other libraries, in terms of the operations of a model and `x`: name, formula, and for which function of
    this name it holds."""

def definition(line: str) -> tuple[Definition | None, list[Problem]]:
    """Reads an `op` line. `None` if it cannot be read; and all mistakes."""

def results(
    line: str, operands: list[list[tuple[str, int | None]]], named: list[tuple[str, int | None]]
) -> tuple[list[list[str]], str | None]:
    """The axes of each result of the operation that this `op` line defines, or what is wrong. It gets the axes of each operand
    and the axes that the call names, each with its size if that is known."""

def decimal(n: float) -> str | None:
    """`0.00001` → `1e-5`, `3.0` → `3`. `None` for NaN."""

def dtypes() -> tuple[list[str], list[str], str]:
    """The names of the element types, those of them for whole numbers, and the one of an input that says none."""

def names() -> tuple[list[str], int]:
    """Words that cannot be names, and the length of the longest name."""
