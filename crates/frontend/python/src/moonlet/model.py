"""From a function to the text of a logical program, and from there to a plan."""

from __future__ import annotations

import sys

from ._text import Answer, Model, Plan, UpTo

if sys.version_info >= (3, 14):
    from ._eval import build
else:
    from typing import NoReturn

    from .errors import needs_new_python

    def build(*_: object, **__: object) -> NoReturn:
        raise RuntimeError(needs_new_python())


__all__ = ["Answer", "Model", "Plan", "UpTo", "build"]
