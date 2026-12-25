"""What a comparison says of a plan."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from ..errors import Problem

type Kind = Literal["matches", "matches if", "same", "looks equal", "different", "unclear"]


@dataclass(frozen=True, repr=False)
class Answer:
    """What `Plan.follow` and `Plan.same` find. `print` shows all of it.

    It is true only for `matches` and `same`, so a test can say `assert plan.follow("logs", inputs="inputs")`. With a condition, or if a few
    random inputs only look equal, it is false."""

    kind: Kind
    """`matches` or `matches if`, `looks equal`, `different`, `unclear` from `follow`, and `same`, `different`, `unclear` from `same`."""
    conditions: tuple[str, ...] = ()
    """For `matches if`: what has to be true besides."""
    problems: tuple[Problem, ...] = ()
    """What differs, or is not known. From `follow`, `ranks` says who does it, and `place` is a line of the PyTorch program. From `same`,
    `place` is in the Python code of the model."""
    notes: tuple[str, ...] = ()
    """What is good to know, and no mistake."""
    help: tuple[str, ...] = ()
    """From `follow`: how to repair it, with what to do first, if that can be said for sure."""
    _first: str = field(default="", compare=False)

    def __bool__(self) -> bool:
        return self.kind in ("matches", "same")

    def _lines(self) -> Iterator[str]:
        yield self._first or self.kind
        yield from map(str, self.problems)
        yield from (f"help: {h}" for h in self.help)
        yield from (f"note: {n}" for n in self.notes)

    def __str__(self) -> str:
        return "\n".join(self._lines()).replace("\n", "\n  ")

    def __repr__(self) -> str:
        """In one line, because this is what pytest shows of an `assert`: `<different: rank 0, train.py:12: …>`."""
        first, *more = (line.splitlines()[0] for line in self._lines())
        return f"<{': '.join([first, *more[:1]])}{f' (and {len(more) - 1} more)' if len(more) > 1 else ''}>"
