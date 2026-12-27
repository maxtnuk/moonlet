"""What the body of a model function may contain."""

import ast
from collections.abc import Iterator

STATEMENTS = (ast.Assign, ast.AnnAssign, ast.Return, ast.If, ast.For, ast.Pass)


EXPRESSIONS = (
    ast.Name,
    ast.Attribute,
    ast.Call,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


WORDS: dict[type[ast.AST], tuple[str, ...]] = {
    ast.AugAssign: (
        "`+=` and the like cannot be used, because a value never changes",
        "write `x = x + y`: that makes a new value and calls it `x`",
    ),
    ast.While: ("`while` cannot be used", "write a `for` loop over `range(…)` or over the layers"),
    ast.Break: ("`break` cannot be used", "give the loop the right range"),
    ast.Continue: ("`continue` cannot be used", "put the rest of the loop in an `if`"),
    ast.FunctionDef: ("a function cannot be defined inside a model function", "define it outside"),
    ast.ClassDef: ("a class cannot be defined inside a model function", "define it outside"),
    ast.Import: ("`import` cannot be used inside a model function", "import at the top of the file"),
    ast.ImportFrom: ("`import` cannot be used inside a model function", "import at the top of the file"),
    ast.Lambda: ("`lambda` cannot be used", "write a function with `def`"),
    ast.NamedExpr: ("`:=` cannot be used", "give the value a name on a line of its own"),
    ast.Starred: ("`*` cannot be used in a list of values", "write the values one by one"),
    ast.JoinedStr: ("f-strings cannot be used",),
    ast.Raise: ("`raise` cannot be used", "check settings before calling `Model`"),
    ast.Assert: ("`assert` cannot be used", "check settings before calling `Model`"),
    ast.Try: ("`try` cannot be used",),
    ast.With: ("`with` cannot be used",),
    ast.Match: ("`match` cannot be used", "write `if` and `elif`"),
    ast.Yield: ("`yield` cannot be used",),
    ast.Await: ("`await` cannot be used",),
    ast.ListComp: ("a list with `for` inside cannot be used", "write a `for` loop"),
    ast.GeneratorExp: ("a generator cannot be used", "write a `for` loop"),
    ast.Set: ("a set cannot be used in a formula", "a shape like `{tok, hidden}` belongs after a colon: `h: {tok, hidden} = …`"),
}


def names_of(target: ast.expr) -> list[ast.Name] | None:
    """The names on the left of `x = …` or `x, y = …`. `None` for anything else, such as `x[0] = …`."""
    all = target.elts if isinstance(target, ast.Tuple) else [target]
    return [n for n in all if isinstance(n, ast.Name)] if all and all_names(all) else None


def all_names(nodes: list[ast.expr]) -> bool:
    return all(isinstance(n, ast.Name) for n in nodes)


def is_text(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)


def scan(body: list[ast.stmt]) -> Iterator[tuple[ast.AST, tuple[str, ...]]]:
    """Everything that cannot be read, also in branches that are not taken now."""
    for s in body:
        if isinstance(s, ast.Expr):
            yield (
                s,
                (
                    "this line has no effect on the model: its value is not used",
                    "only assignments, `return`, `if` and `for` can be lines of a model function",
                ),
            )
            continue
        if not isinstance(s, STATEMENTS):
            yield s, WORDS.get(type(s), (f"`{type(s).__name__.lower()}` cannot be used in a model function",))
            continue
        inside: list[ast.expr | None] = []
        match s:
            case ast.Assign(targets=targets, value=value):
                if len(targets) > 1:
                    yield s, ("`a = b = …` cannot be used", "write one line for each name")
                elif names_of(targets[0]) is None:
                    yield targets[0], ("only names can be assigned to", "values do not change. To replace entries of a tensor, use `put`")
                inside = [value]
            case ast.AnnAssign(target=target, value=value):
                if not isinstance(target, ast.Name) or value is None:
                    yield s, ("a shape can only be given together with a value: `h: {tok, hidden} = …`",)
                inside = [value]
            case ast.Return(value=value):
                if value is None:
                    yield s, ("a model function has to return a tensor",)
                inside = [value]
            case ast.If(test=test, body=a, orelse=b):
                inside = [test]
                yield from scan(a)
                yield from scan(b)
            case ast.For(target=target, iter=it, body=a, orelse=b):
                if names_of(target) is None:
                    yield target, ("only names can be assigned to",)
                if b:
                    yield b[0], ("`else` after `for` cannot be used",)
                inside = [it]
                yield from scan(a)
        for e in inside:
            yield from scan_value(e)


def scan_value(e: ast.AST | None) -> Iterator[tuple[ast.AST, tuple[str, ...]]]:
    if e is None:
        return
    if not isinstance(e, EXPRESSIONS):
        yield e, WORDS.get(type(e), (f"this cannot be used in a model function: `{type(e).__name__}`",))
        return
    if isinstance(e, ast.keyword) and e.arg is None:
        yield e, ("`**` cannot be used in a call", "write the arguments one by one")
    for c in ast.iter_child_nodes(e):
        yield from scan_value(c)
