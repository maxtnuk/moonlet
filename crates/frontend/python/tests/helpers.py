"""What the tests have in common."""

import re

import pytest

from moonlet import _native
from moonlet.errors import ModelError
from moonlet.model import Model

SIZES = {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3}


def sizes_of(model) -> dict[str, int]:
    return {str(a): SIZES[str(a)] for a in model.__type_params__}


def text_of(model, sizes=None, /, warnings=(), **settings) -> str:
    """The text of a model without mistakes. The checker in Rust finds none either, and would write it in the same way."""
    m = Model(model, sizes or sizes_of(model), **settings)
    assert {w.message.split(" `p_")[0] for w in m.check()} == {*warnings}
    assert _native.canonical(m.text) == (m.text, [])
    return m.text


def body(text: str, name: str) -> list[str]:
    """The lines of one function, without its head."""
    lines = text.split("\n")
    at = next(i for i, l in enumerate(lines) if l.startswith(name + "("))
    end = next(i for i in range(at, len(lines)) if lines[i].startswith("  return"))
    return [l.strip() for l in lines[at + 1 : end + 1]]


def fails(*says: str, f, sizes=None, **settings) -> ModelError:
    with pytest.raises(ModelError) as e:
        Model(f, sizes or sizes_of(f), **settings).check()
    for s in says:
        assert s in str(e.value)
    return e.value


def with_comments(text: str, file: str, models: dict) -> str:
    """The text of a file with what is said about its models, as comments under the lines.

    `models` has the settings of each, and `sizes` if they are not `SIZES`."""
    said: dict[int, list[str]] = {}
    for model, settings in models.items():
        settings = {"sizes": None} | settings
        for p in fails(f=model, **settings).problems:
            assert p.place.file == file
            # a mistake at the very beginning of a line leaves room for the #
            column = max(p.place.column, 2)
            lines = ["^" * (p.place.end - column) + " " + p.message]
            lines += ["| " + l.removeprefix("  ") for l in _native.draw(p.shapes).splitlines()]
            lines += [f"help: {h}" for h in p.help]
            lines += [f"in {name}, called at: {at.text.strip()}" for name, at in p.calls]
            said.setdefault(p.place.line, []).extend("#" + " " * (column - 2) + l for l in lines)
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        if not re.match(r"# *(\^+|\||help:|in \w+, called at:) ", line):
            out.append(line)
        out += said.get(n, [])
    return "\n".join(out)
