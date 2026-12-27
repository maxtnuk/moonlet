"""Finding the source of a function or class, and making sure that it is the source of what is loaded."""

import ast
import linecache
from collections.abc import Iterator
from dataclasses import dataclass
from types import CodeType, FunctionType

from ..errors import ModelError, Place, Problem
from .imports import Imports


@dataclass(frozen=True)
class File:
    name: str
    lines: list[str]
    tree: ast.Module
    codes: dict[tuple[str, int], list[CodeType]]
    """The code objects that the file compiles to, by name and first line."""
    imports: Imports

    def place(self, node: ast.AST) -> Place:
        return Place._of(self.name, self.lines, node)

    def changed(self, what: str) -> ModelError:
        return fail(
            f"{what} is not what {self.name} says now",
            "the file has changed since it was imported, or a program changed the function. Start Python again",
        )


def codes(code: CodeType) -> Iterator[CodeType]:
    yield code
    for c in code.co_consts:
        if isinstance(c, CodeType):
            yield from codes(c)


def fail(message: str, *help: str) -> ModelError:
    return ModelError([Problem(message, help=help)])


class Sources:
    """The files of one model. Each is read once."""

    def __init__(self) -> None:
        self.files: dict[str, File] = {}

    def file(self, name: str, module: dict, what: str) -> File:
        if name in self.files:
            return self.files[name]
        advice = "write it in a `.py` file and import it"
        if name.startswith("<"):
            raise fail(f"{what} has no source file: it was typed in or made by a program ({name})", advice)
        linecache.checkcache(name)
        lines = linecache.getlines(name, module)
        if not lines:
            raise fail(f"the source of {what} cannot be read: {name}", advice)
        text = "".join(lines)
        try:
            tree, code = ast.parse(text, name), compile(text, name, "exec", dont_inherit=True)
        except SyntaxError as e:
            raise fail(f"{name} has changed since {what} was imported, and is not valid Python now: {e}", "start Python again") from None
        found: dict[tuple[str, int], list[CodeType]] = {}
        for c in codes(code):
            found.setdefault((c.co_name, c.co_firstlineno), []).append(c)
        self.files[name] = File(name, lines, tree, found, Imports(tree, module))
        return self.files[name]

    def function(self, fn: FunctionType) -> tuple[File, ast.FunctionDef]:
        what, code = f"the function `{fn.__qualname__}`", fn.__code__
        if code.co_name == "<lambda>":
            raise fail(f"{what} is a `lambda`", "write it with `def`")
        file = self.file(code.co_filename, fn.__globals__, what)
        # equal code: the same instructions, names and lines
        if code in file.codes.get((code.co_name, code.co_firstlineno), []):
            for node in ast.walk(file.tree):
                if isinstance(node, ast.FunctionDef) and node.name == code.co_name and first_line(node) == code.co_firstlineno:
                    return file, node
                if isinstance(node, ast.AsyncFunctionDef) and node.name == code.co_name and first_line(node) == code.co_firstlineno:
                    raise ModelError([Problem("a model function cannot be `async`", file.place(node))])
        raise file.changed(what)

    def cls(self, cls: type, module: dict) -> tuple[File, ast.ClassDef]:
        what = f"the class `{cls.__qualname__}`"
        annotate = cls.__annotate__
        if not isinstance(annotate, FunctionType):
            # no weights, or annotations kept as text; the shapes are compared below in both cases
            name = getattr(module.get("__spec__"), "origin", None) or module.get("__file__") or "<unknown>"
        else:
            name = annotate.__code__.co_filename
        file = self.file(name, module, what)
        line = cls.__dict__.get("__firstlineno__")
        for node in ast.walk(file.tree):
            if isinstance(node, ast.ClassDef) and node.name == cls.__name__ and first_line(node) == line:
                if isinstance(annotate, FunctionType):
                    c = annotate.__code__
                    same = c in file.codes.get((c.co_name, c.co_firstlineno), [])
                else:
                    now = {
                        n.target.id: ast.unparse(n.annotation)
                        for n in node.body
                        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                    }
                    same = now == {k: v for k, v in cls.__dict__.get("__annotations__", {}).items()}  # noqa: RUF063
                if same:
                    return file, node
        raise file.changed(what)


def first_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])
