"""From a function to the text of a logical program, and from there to a system."""

from ._eval import build
from ._text import Model, System

__all__ = ["Model", "System", "build"]
