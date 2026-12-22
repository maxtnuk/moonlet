"""Finished text."""

from dataclasses import dataclass, field

from .._errors import Place
from .parts import Axis, Call, Function, Mark, Renamed, Text, join, renamed


@dataclass
class Page:
    """Finished text, and where it came from."""

    lines: list[str] = field(default_factory=list)
    marks: list[list[tuple[int, int, Place]]] = field(default_factory=list)
    """For every line: from, to, and the Python code that wrote it. Outer parts come after inner ones."""

    def add(self, text: Text, indent: str = "") -> None:
        line, marks = [indent], []
        at = len(indent)

        def put(s: str) -> None:
            nonlocal at
            line.append(s)
            at += len(s)

        def walk(text: Text) -> None:
            for t in text:
                match t:
                    case str():
                        put(t)
                    case Axis():
                        put(t.name)
                    case Call():
                        put(t.function.name)
                    case Renamed():
                        put("".join(f", {a}={b}" for a, b in renamed(t.call).items()))
                    case Mark():
                        start = at
                        walk(t.parts)
                        marks.append((start, at, t.file.place(t.node)))

        walk(text)
        self.lines.append("".join(line))
        self.marks.append(marks)

    def place(self, line: int, column: int | None = None, length: int = 1) -> Place | None:
        """The Python code that wrote a part of the text. Without a column: that wrote the line."""
        if not 1 <= line <= len(self.marks):
            return None
        marks = self.marks[line - 1]
        if column is None:
            return marks[-1][2] if marks else None
        here = [m for m in marks if m[0] < column and column + max(length, 1) - 1 <= m[1]]
        return min(here, key=lambda m: m[1] - m[0])[2] if here else marks[-1][2] if marks else None


def add_head(page: Page, f: Function) -> None:
    """In one line, or if that is long, with one input in each."""
    page.add((f"{f.name}(", *join(f.inputs, ", "), ")", *f.tail))
    if len(page.lines[-1]) <= 100:
        return
    del page.lines[-1], page.marks[-1]
    for i, t in enumerate(f.inputs):
        end = (")", *f.tail) if i == len(f.inputs) - 1 else (",",)
        page.add((*(() if i else (f"{f.name}(",)), *t, *end), " " * (len(f.name) + 1) if i else "")
