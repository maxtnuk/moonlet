"""Parts of the sentences in errors and warnings."""

from __future__ import annotations

import difflib
import os
import sys
from collections.abc import Callable, Iterable


def code(x: object) -> str:
    return f"`{x}`"


def codes(all: Iterable[object], between: str = ", ") -> str:
    """`codes(["a", "b"], " and ")` → `` `a` and `b` ``"""
    return between.join(map(code, all))


def in_file(before: str, after: str) -> str:
    """A line of a placement: `("k →", "whole")` → `k → whole`, `("node,chip", "ffn")` → `node,chip: ffn`"""
    return f"{before}{'' if before.endswith('→') else ':'} {after}"


def help_text(help: Iterable[str | tuple[str, str]], line: Callable[[str, str], str] = in_file, words: Callable[[str], str] = str) -> str:
    """The parts of a help. The pairs in it are lines of a placement."""
    return "".join(words(part) if isinstance(part, str) else code(line(*part)) for part in help)


def shown(file: str) -> str:
    """The path from the current folder, for a file in it: `/work/models/mlp.py` → `models/mlp.py` in `/work`."""
    try:
        short = os.path.relpath(file)
    except ValueError:
        return file
    return file if short.startswith("..") else short


def near(word: str, all: Iterable[str]) -> tuple[str, ...]:
    """`near("hiden", ["tok", "hidden"])` → ``("did you mean `hidden`?",)``"""
    found = difflib.get_close_matches(word, sorted(set(all)), 1, 0.7)
    return (f"did you mean `{found[0]}`?",) if found else ()


def needs_new_python() -> str:
    return (
        f"models need Python 3.14 or newer, and this is {'.'.join(map(str, sys.version_info[:3]))}. "
        "Before 3.14 there are `moonlet.torch`, `Plan.of` and `Plan.follow` of `moonlet.model`, and `moonlet.view.show`"
    )
