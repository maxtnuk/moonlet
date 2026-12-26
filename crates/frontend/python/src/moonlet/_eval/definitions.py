"""Operations that a model defines with `moonlet.ops.op`: what they are, and calling them.

What a definition means is asked of Rust. Here is only what Python adds: the head of the function, and the call.
"""

import ast
import re
from typing import TYPE_CHECKING, Any

from .. import _native
from .._source import File, Param, Reported, is_text
from .._text import Axis, Mark, Text, concat, join
from ..ops import Operation
from .part import Part
from .values import Expr, Frame, Several, Tensor, shape

if TYPE_CHECKING:
    from .builder import Builder

TYPES = {"axis": "Axis", "new axis": "NewAxis", "number": "int", "decimal": "float"}
"""The kinds of arguments, as the head of the function writes them."""

LARGEST = 1 << 53
"""From here on, not every whole number is one in the text."""


class Definitions(Part):
    def __init__(self, b: Builder) -> None:
        super().__init__(b)
        self.known: dict[Operation, tuple[_native.Definition, list[Param]] | None] = {}
        """`None` for a definition with a mistake."""

    def call(self, f: Frame, node: ast.Call, op: Operation, called: str) -> Expr:
        if op not in self.known:
            self.known[op] = None
            self.known[op] = self.read(op)
        if (known := self.known[op]) is None:
            raise Reported
        d, params = known
        name = op.head.__name__
        args = self.b.calls.match(f, node, called, params)
        self.b.need(f, node, name, d.line)
        operands = [self.b.expressions.tensor(f, args[n]) for n in d.operands]
        types = [t for t, _ in operands]
        options: list[Text] = []
        named: list[Axis] = []
        for key, kind, having in d.arguments:
            n = args.get(key, node)
            match kind:
                case "axis":
                    a = self.b.names.axis(f, n)
                    for i in having:
                        self.b.expressions.has(f, n, types[i], "the value" if len(types) == 1 else d.operands[i])
                    text: Text = a
                case "new axis":
                    a = self.new_axis(f, n, key, types)
                    text = concat(a, f":{a.size}")
                case _:
                    default = next(p.default for p in params if p.name == key)
                    v = self.b.expressions.setting(f, n, key) if key in args or not default else default[0]
                    text = self.b.operations.decimal(f, n, key, v) if kind == "decimal" else self.whole(f, n, key, v)
            if kind in ("axis", "new axis"):
                named.append(a)
            options.append(concat(key, "=", Mark(f.d.file, n, text)))
        results = self.results(f, node, d, types, named)
        text = concat(name, "(", join(", ", [*(e.text for _, e in operands), *options]), ")")
        return Expr(results[0] if len(results) == 1 else Several(results), text)

    def new_axis(self, f: Frame, node: ast.expr, key: str, types: list[Tensor]) -> Axis:
        pair = self.b.expressions.choose(f, node)
        if not isinstance(pair, ast.Tuple) or len(pair.elts) != 2:
            self.wrong(f, node, f"{key} has to be a new axis and its size, not {ast.unparse(pair)}", f"write {key}=(best, 2)")
            raise Reported
        axis, size = pair.elts
        n = self.b.expressions.setting(f, size, f"the size of {key}")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            self.wrong(f, size, f"a size has to be a number from 1, not {n!r}")
            raise Reported
        there = next((t.axes for t in types if isinstance(axis, ast.Name) and f.axes.get(axis.id) in t.axes), types[0].axes)
        return self.b.operations.made(f, axis, n, there)

    def whole(self, f: Frame, node: ast.AST, key: str, n: Any) -> str:
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n < LARGEST:
            self.wrong(f, node, f"{key} has to be a whole number that is at least 0, not {n!r}")
            raise Reported
        return str(n)

    def results(self, f: Frame, node: ast.Call, d: _native.Definition, types: list[Tensor], named: list[Axis]) -> tuple[Tensor, ...]:
        say = lambda a: (a.name, a.size if isinstance(a.size, int) else None)
        found, wrong = _native.results(d.line, [[say(a) for a in t.axes] for t in types], [say(a) for a in named])
        if wrong:
            self.wrong(f, node, wrong, *(f"{n} is {shape(t.axes)}" for n, t in zip(d.operands, types, strict=True)))
            raise Reported
        # in one build, no two axes have the same name
        axes = {a.name: a for a in [*(a for t in types for a in t.axes), *named]}
        return tuple(Tensor(tuple(axes[n] for n in r)) for r in found)

    def read(self, op: Operation) -> tuple[_native.Definition, list[Param]] | None:
        """The decorator and the head have to say the same. `None` if there is a mistake."""
        file, node = self.b.reader.sources.function(op.head)
        name = node.name
        match node.decorator_list:
            case [ast.Call(args=[ast.Constant(value=str(text)) as literal], keywords=[])]:
                pass
            case [ast.Call(args=[given, *_])]:
                return self.b.report(file, given, f"the definition of {name} has to be written here, in quotes")
            case more:
                return self.b.report(file, more[0], f"op has to be the only decorator of {name}")
        if text != op.definition:
            return self.b.report(file, literal, f"{name} was defined with another text: {op.definition}", "Start Python again")
        if text.split()[:1] == [name]:
            return self.b.report(file, part(file, literal, 0, len(name)), f"{name} is the name already, so leave it out here")
        if "\n" in text:
            return self.b.report(file, literal, "a definition is one line")
        before = f"op {name} "
        # with this definition, only the name can be wrong
        for p in _native.definition(before + "x{*} -> {*}")[1]:
            return self.b.report(file, node, p.message, "choose another name")
        d, problems = _native.definition(before + text)
        for p in problems:
            at = p.place[1] - 1 - len(before) if p.place else -1
            here = part(file, literal, at, p.place[2]) if p.place and at >= 0 else literal
            self.b.report(file, here, p.message, 'a definition is written like "x{*, over} -> {*, over} whole over"')
        if d is None:
            return None
        a = node.args
        places, by_name = [p.arg for p in (*a.posonlyargs, *a.args)], [p.arg for p in a.kwonlyargs]
        if places != d.operands or {*by_name} != {k for k, *_ in d.arguments} or a.vararg or a.kwarg or node.type_params:
            values = [f"{n}: Tensor" for n in d.operands]
            head = ", ".join(values + ["*"] * bool(d.arguments) + [f"{k}: {TYPES[kind]}" for k, kind, _ in d.arguments])
            return self.b.report(
                file, node, f"the head of {name} does not say the same as its definition", f"write def {name}({head}): ..."
            )
        params = self.b.operations.signature(op.head)
        numbers = {k for k, kind, _ in d.arguments if kind in ("number", "decimal")}
        for p, n in zip(params, [*a.posonlyargs, *a.args, *a.kwonlyargs], strict=True):
            if p.name not in numbers and p.name in {q.arg for q in defaults(a)}:
                return self.b.report(file, n, f"{p.name} is no number, so it can have no default")
        body = node.body[1:] if is_text(node.body[0]) else node.body
        if any(not isinstance(s, ast.Pass) and ast.unparse(s) != "..." for s in body):
            return self.b.report(
                file,
                body[0],
                f"nothing would run this: what {name} computes is up to the device program",
                f"for a formula, remove @op{function(name, d)}",
                "only if a device program of yours computes it, write ... here",
            )
        return d, params


def function(name: str, d: _native.Definition) -> str:
    """How to write the function that computes what `d` says. `x{*, over}` needs a name for the other axes: `f[rest, over](x: {rest, over})`"""
    axes = [k for k, kind, _ in d.arguments if kind == "axis"]
    if any(kind == "new axis" for _, kind, _ in d.arguments):
        return f" and write the axes of its inputs, as in def {name}[tok, hidden](x: {{tok, hidden}}):"
    shape = lambda s: "{" + (s.replace("*", "rest") if axes else s.replace("*", "...")) + "}"
    before, after = d.line.split(" -> ")
    inputs = [f"{n}: {shape(s)}" for n, s in re.findall(r"(\w+)\{(.*?)\}", before)]
    numbers = [f"{k}: {TYPES[kind]}" for k, kind, _ in d.arguments if kind != "axis"]
    results = [shape(s) for s in re.findall(r"\{(.*?)\}", after)]
    returns = f" -> {results[0]}" if len(results) == 1 else ""
    head = f"def {name}{'[' + ', '.join(['rest', *axes]) + ']' if axes else ''}({', '.join(inputs + ['*'] * bool(numbers) + numbers)}){returns}:"
    return (f", leave {' and '.join(k + '=' for k in axes)} out of the calls," if axes else "") + f" and write {head}"


def defaults(a: ast.arguments) -> list[ast.arg]:
    flat = [*a.posonlyargs, *a.args]
    return flat[len(flat) - len(a.defaults) :] + [p for p, v in zip(a.kwonlyargs, a.kw_defaults, strict=True) if v]


def part(file: File, node: ast.Constant, start: int, length: int) -> ast.AST:
    """These characters of a text in quotes, or all of the text if the source has it in another form, as over several lines."""
    line = file.lines[node.lineno - 1].encode()
    text = str(node.value)
    if node.lineno != node.end_lineno or line[node.col_offset + 1 : (node.end_col_offset or 0) - 1] != text.encode():
        return node
    at = [node.col_offset + 1 + len(text[:n].encode()) for n in (start, start + length)]
    return ast.Constant(text, lineno=node.lineno, col_offset=at[0], end_lineno=node.lineno, end_col_offset=max(at[1], at[0] + 1))
