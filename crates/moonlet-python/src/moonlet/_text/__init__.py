"""The text of a logical program, while it is made and when it is finished."""

from .page import Page, add_head
from .parts import Axis, Call, Function, Mark, Renamed, Text, below, join, key, seen_in

__all__ = ["Axis", "Call", "Function", "Mark", "Page", "Renamed", "Text", "add_head", "below", "join", "key", "seen_in"]
