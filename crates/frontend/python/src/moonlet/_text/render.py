"""From components to lines: the only place that knows about indents, widths and empty lines."""

from collections.abc import Iterator

from .components import Axis, Block, Call, Document, End, Hanging, Mark, Renamed, Rows, Section, Text, concat, join, pieces
from .page import Line, Page

INDENT = "  "
WIDTH = 100
"""`Hanging` is longer than this only if one part is."""


def render(block: Block) -> Page:
    return Page(tuple(layout(block, "")))


def layout(block: Block, indent: str) -> Iterator[Line]:
    match block:
        case Document(sections=sections):
            for i, s in enumerate(sections):
                if i:
                    yield Line("")
                yield from layout(s, indent)
        case Section(head=head, body=body):
            yield from layout(head, indent)
            for b in body:
                yield from layout(b, indent + INDENT)
        case Rows(by=by, rows=rows):
            # the last column needs no spaces after it
            widths = [max(len(line(c).text) for c in column) for column in zip(*(r[:-1] for r in rows), strict=True)]
            for r in rows:
                cells = [concat(c, " " * (w - len(line(c).text))) for c, w in zip(r, widths)]
                yield line(join(by, [*cells, r[-1]]), indent)
        case Hanging(start=start, parts=parts, end=end):
            whole = line(concat(start, join(", ", parts), end), indent)
            if len(whole.text) <= WIDTH or not parts:
                yield whole
                return
            for i, p in enumerate(parts):
                after = "," if i < len(parts) - 1 else end
                yield line(concat(p, after), indent + " " * len(start)) if i else line(concat(start, p, after), indent)
        case _:
            yield line(block, indent)


def line(text: Text, indent: str = "") -> Line:
    out, at = [indent], len(indent)
    open: list[int] = []
    marks = []
    for p in pieces(text):
        match p:
            case Mark():
                open.append(at)
                continue
            case End(mark=m):
                marks.append((open.pop(), at, m.file.place(m.node)))
                continue
            case str():
                assert "\n" not in p, "lines are components"
                s = p
            case Axis():
                s = p.name
            case Call():
                s = p.function.name
            case Renamed():
                s = "".join(f", {a}={b}" for a, b in renamed(p.call).items())
        out.append(s)
        at += len(s)
    return Line("".join(out), tuple(marks))


def renamed(c: Call) -> dict[str, str]:
    f = c.function
    names = {a.name: b.name for a, b in zip(f.axes, c.axes, strict=True) if a.name != b.name}
    # another function below uses this name for something that is renamed there. Saying it again keeps them apart
    names |= {b: b for b in list(names.values()) if b in f.used and b not in names}
    return names
