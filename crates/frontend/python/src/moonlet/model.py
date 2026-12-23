"""From a function to the text of a logical program, and from there to a system."""

from ._eval import build
from ._text import Model, System, UpTo

__all__ = ["Model", "System", "UpTo", "build"]
