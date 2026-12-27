"""What the parts of a `Builder` have in common."""

import ast
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .._native import Row
from .values import NOTHING, Expr, Frame

if TYPE_CHECKING:
    from .builder import Builder


class Part:
    """Evaluating goes around in circles: a formula has calls, a call has lines, and a line has formulas. So the parts
    do not import each other, but reach each other through the builder."""

    def __init__(self, b: Builder) -> None:
        self.b = b

    def wrong(self, f: Frame, node: ast.AST, message: str, *help: str, shapes: Sequence[Row] = ()) -> Expr:
        self.b.report(f.d.file, node, message, *help, shapes=shapes)
        return NOTHING
