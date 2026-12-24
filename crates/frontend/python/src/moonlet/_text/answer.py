"""What a comparison says of a plan."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from ..errors import Problem

type Kind = Literal["same", "different", "unclear"]


@dataclass(frozen=True, repr=False)
class Answer:
    """What `Plan.same` finds. `print` shows all of it. It is true only for `same`."""

    kind: Kind
    problems: tuple[Problem, ...] = ()
    """What differs, or is not known. `place` is in the Python code of the model."""
    notes: tuple[str, ...] = ()
    """What is good to know, and no mistake."""

    def __bool__(self) -> bool:
        return self.kind == "same"

    def _lines(self) -> Iterator[str]:
        yield self.kind
        yield from map(str, self.problems)
        yield from (f"note: {n}" for n in self.notes)

    def __str__(self) -> str:
        return "\n".join(self._lines()).replace("\n", "\n  ")

    def __repr__(self) -> str:
        """In one line, because this is what pytest shows of an `assert`: `<different: mlp.py:12:5: …>`."""
        first, *more = (line.splitlines()[0] for line in self._lines())
        return f"<{': '.join([first, *more[:1]])}{f' (and {len(more) - 1} more)' if len(more) > 1 else ''}>"
