"""Which names of a file come from an import that a program does, instead of an `import` statement.

A model has to say what it is made of. After `lib = importlib.import_module(name)`, the same file could give another
text each time, and no editor could follow it."""

import ast
import builtins
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Any

IMPORTERS = frozenset(
    ["importlib", "importlib.util", "importlib._bootstrap", "importlib._bootstrap_external", "_frozen_importlib", "runpy"]
)

ADVICE = "a model can only use what an `import` statement at the top of the file gives"


def importer(v: object) -> bool:
    """Whether `x` imports, such as `importlib.import_module`."""
    return v is builtins.__import__ or (callable(v) and getattr(v, "__module__", None) in IMPORTERS)  # noqa: TID251


class Imports:
    """The names of a file, by how they got their value."""

    def __init__(self, tree: ast.Module, module: dict[str, Any]) -> None:
        self.module = module
        self.dynamic: set[str] = set()
        """Names from a call that imports, or computed from such a name."""
        self.called: set[str] = set()
        """Names from any other call. That is fine for all but modules."""
        for s in statements(tree.body):
            self.follow(s)

    def allows(self, name: str, v: object) -> bool:
        """May a model use this name of the file, which has the value `v`?"""
        return name not in self.dynamic and not (isinstance(v, ModuleType) and (name in self.called or made(v)))

    def follow(self, s: ast.stmt) -> None:
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            now = [(a.asname or a.name).split(".")[0] for a in s.names]
        elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            now = [s.name]
        else:
            inside = [n for e in ast.iter_child_nodes(s) if isinstance(e, (ast.expr, ast.withitem)) for n in ast.walk(e)]
            now = [n.id for n in inside if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            calls = [n.func for n in inside if isinstance(n, ast.Call)]
            uses = {n.id for n in inside if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            if uses & self.dynamic or any(importer(self.value(c)) for c in calls):
                self.dynamic.update(now)
                return
            if calls:
                self.called.update(now)
                self.dynamic.difference_update(now)
                return
        # what counts is the last line that gives the name a value
        self.dynamic.difference_update(now)
        self.called.difference_update(now)

    def value(self, e: ast.expr) -> object:
        """What `a` or `a.b` is, without running anything."""
        if isinstance(e, ast.Name):
            return self.module.get(e.id, vars(builtins).get(e.id))
        if isinstance(e, ast.Attribute) and isinstance(m := self.value(e.value), ModuleType):
            return vars(m).get(e.attr)
        return None


def made(m: ModuleType) -> bool:
    """Is this a module that no import statement would give?"""
    return sys.modules.get(m.__name__) is not m


def statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """The statements that run when the file is imported, also inside of `if`, `try` and `with`."""
    for s in body:
        yield s
        if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for part in ast.iter_child_nodes(s):
                if isinstance(part, ast.stmt):
                    yield from statements([part])
                elif isinstance(part, (ast.ExceptHandler, ast.match_case)):
                    yield from statements(part.body)
