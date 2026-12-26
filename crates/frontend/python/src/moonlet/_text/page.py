"""Finished text, and where it came from."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import Place


@dataclass(frozen=True)
class Line:
    text: str
    marks: tuple[tuple[int, int, Place], ...] = ()
    """From, to, and the Python code that wrote it. Outer parts come after inner ones."""


@dataclass(frozen=True)
class Page:
    lines: tuple[Line, ...]

    @property
    def text(self) -> str:
        return "".join(l.text + "\n" for l in self.lines)

    def place(self, line: int, column: int | None = None, length: int = 1) -> Place | None:
        """The Python code that wrote a part of the text. Without a column: the code that wrote the line."""
        if not 1 <= line <= len(self.lines):
            return None
        marks = self.lines[line - 1].marks
        if column is None:
            return marks[-1][2] if marks else None
        here = [m for m in marks if m[0] < column and column + max(length, 1) - 1 <= m[1]]
        return min(here, key=lambda m: m[1] - m[0])[2] if here else marks[-1][2] if marks else None
