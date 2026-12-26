"""What is said to an import of a name from the wrong module, such as `from moonlet.model import op`."""

import dis
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

FIRST = {
    "build": "from moonlet.model import build",
    "Placement": "from moonlet.placement import Placement, compile",
    "compile": "from moonlet.placement import Placement, compile",
    "Topology": "from moonlet.topology import Topology",
}


def say_where(module: ModuleType, others: tuple[ModuleType, ...], unknown: Callable[[str], str] | None = None) -> None:
    """Gives `module` a `__getattr__` for the names that are in one of `others`. `unknown`: what to say of a name that is in none."""

    def ask(name: str) -> Any:
        caller = sys._getframe(1)
        # Python replaces the text of an AttributeError in an import by its own, which would be to import the module placement for Placement
        if not name.startswith("_") and dis.opname[caller.f_code.co_code[caller.f_lasti]] == "IMPORT_FROM":
            where = next((m.__name__ for m in others if name in m.__all__), None)
            if where:
                # an import stops at its first name, and the others are asked for in the same line
                help = f"write {'; '.join(dict.fromkeys(FIRST.values()))}" if name in FIRST else f"from {where} import {name}"
                itself = "moonlet itself" if module.__name__ == "moonlet" else module.__name__
                raise ImportError(f"{name} is not in {itself}, but in {where}\n  help: {help}", name=name)
            if unknown:
                raise ImportError(unknown(name), name=name)
        raise AttributeError(f"module {module.__name__!r} has no attribute {name!r}", name=name)

    # set from outside, or a type checker would accept every name
    module.__dict__["__getattr__"] = ask
