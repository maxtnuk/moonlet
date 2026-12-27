"""Errors and warnings at the line of the user that called this package, and not at a line of the package."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from functools import wraps
from warnings import warn

from ._given import Caller
from .errors import ModelError, PlanWarning, Problem


def at_the_call[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """For what users call: the traceback of a `ModelError` ends at their line, and that of the `FileExistsError` of `save`. Of any other
    exception it stays whole, since that can be a mistake of this package."""

    @wraps(function)
    def call(*args: P.args, **more: P.kwargs) -> R:
        try:
            return function(*args, **more)
        except (ModelError, FileExistsError) as e:
            e.__traceback__ = None
            # `raise e` would add this line
            raise

    return call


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
