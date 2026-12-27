"""What to write if an axis is looked at twice, as in attention: a value cannot have it twice, so one of them needs another name.

    k = dot(x, p.k, over=hidden)                             k = rename(dot(x, p.k, over=hidden), tok, to=t)
    softmax(dot(q, k, over=hd), over=t)                      softmax(dot(q, k, over=hd), over=t)

Only the user knows which side is looked at. So a help names it, and is only given where all the rest is certain."""

import ast
from collections.abc import Iterator

from .._words import codes
from .values import Frame, Stacked, Tensor, Weights, axes_of


def unmade(f: Frame, axis: ast.Name) -> list[str]:
    """Help for `over=t` where nothing has made `t`."""
    found = seen(f, axis)
    if not found:
        return []
    product, asked, looked = found
    left, right = f.values[asked], f.values[looked]
    assert isinstance(left, Tensor) and isinstance(right, Tensor)
    # an axis that weights bring, such as the heads, is there on both sides on purpose
    weights = {a for p in f.d.params if isinstance(v := f.values.get(p.name), Weights | Stacked) for a in axes_of(v)}
    over = {f.axes.get(n) for n in over_of(product)}
    both = [n for n, a in f.axes.items() if a and a in left.axes and a in right.axes and a not in over and a not in weights]
    if len(both) != 1:
        return []
    return look(f, product, [looked, *others(f, product, both[0], axis.id)], both[0], axis.id)


def diagonal(f: Frame, lost: str) -> list[str]:
    """Help for `softmax(dot(q, k, over=hd), over=tok)`, where both have `tok`, and the result should still have it."""
    calls = [(c, n) for c in ast.walk(f.d.node) if isinstance(c, ast.Call) for n in over_nodes(c) if n.id == lost]
    found = [s for c, n in calls if called(c) == "softmax" and (s := seen(f, n)) and lost not in over_of(s[0])]
    if len(found) != 1:
        return []
    ((product, asked, looked),) = found
    if not all(f.axes[lost] in axes_of(f.values[n]) for n in (asked, looked)):
        return []
    names = [looked, *others(f, product, lost, lost)]
    sums = [c for c, _ in calls if called(c) == "dot"]
    if not sums or any(not isinstance(n := c.args[-1], ast.Name) or n.id not in names for c in sums if c.args):
        return []
    unused = [n for n, a in f.axes.items() if a is None]
    taken = {*f.axes, *f.d.locals, *f.d.fn.__globals__}
    to = unused[0] if len(unused) == 1 else next((n for n in ("t", f"{lost}_seen") if n not in taken), None)
    if to is None:
        return []
    lines = sorted({n.lineno for c, n in calls if called(c) == "softmax" or any(isinstance(a, ast.Name) and a.id in names for a in c.args)})
    where = f"line {lines[0]}" if len(lines) == 1 else f"lines {', '.join(map(str, lines[:-1]))} and {lines[-1]}"
    head = "" if to in f.axes else f", and add `{to}` to the brackets after `{f.d.node.name}`"
    first, *rest = look(f, product, names, lost, to)
    return [
        f"here each `{lost}` of `{asked}` only meets the same `{lost}` of `{looked}`. {first[0].upper()}{first[1:]}",
        f"and write `over={to}` for `over={lost}` in {where}{head}",
        *rest,
    ]


def look(f: Frame, product: ast.Call, names: list[str], old: str, new: str) -> list[str]:
    lines = "; ".join(f"{n} = rename({n}, {old}, to={new})" for n in names)
    needs = [] if "rename" in f.d.fn.__globals__ else ["`rename` comes from `moonlet.ops`: `from moonlet.ops import rename`"]
    return [
        f"to look at every `{old}` of {codes(names, ' and ')}, write before line {start(f, product)}: `{lines}`",
        f"with `until={old}` in each rename, a `{old}` looks only at those up to itself",
        *needs,
    ]


def start(f: Frame, node: ast.expr) -> int:
    """The first line of the statement with this product."""
    return max(s.lineno for s in ast.walk(f.d.node) if isinstance(s, ast.stmt) and any(n is node for n in ast.walk(s)))


def called(c: ast.Call) -> str:
    return ast.unparse(c.func).split(".")[-1]


def over_nodes(c: ast.Call) -> list[ast.Name]:
    over = next((k.value for k in c.keywords if k.arg == "over"), None)
    all = over.elts if isinstance(over, ast.Tuple | ast.List) else [over]
    return [n for n in all if isinstance(n, ast.Name)]


def over_of(c: ast.Call) -> set[str]:
    return {n.id for n in over_nodes(c)}


def seen(f: Frame, over: ast.Name) -> tuple[ast.Call, str, str] | None:
    """The only product in what is summed over `over`, and the names of its sides: `dot(q, k, over=hd)`, `q`, `k`."""
    outer = next((c for c in ast.walk(f.d.node) if isinstance(c, ast.Call) and any(n is over for n in over_nodes(c))), None)
    if outer is None or not outer.args:
        return None
    products = [c for n in inside(f, outer.args[0], set()) if isinstance(c := n, ast.Call) and called(c) == "dot"]
    match products:
        case [ast.Call(args=[ast.Name(id=a), ast.Name(id=b)]) as c] if a != b and all(once(f, n) for n in (a, b)):
            return c, a, b
    return None


def inside(f: Frame, node: ast.expr, names: set[str]) -> Iterator[ast.AST]:
    """The parts of a formula, and of the formulas of the names in it: `s * 2` leads to `s = dot(…)`. It does not go into a `dot`."""
    yield node
    if isinstance(node, ast.Call) and called(node) == "dot":
        return
    if isinstance(node, ast.Name) and node.id not in names:
        values = [s.value for s in ast.walk(f.d.node) if isinstance(s, ast.Assign) and any(is_name(t, node.id) for t in s.targets)]
        for v in values:
            yield from inside(f, v, names | {node.id})
    for n in ast.iter_child_nodes(node):
        if isinstance(n, ast.expr):
            yield from inside(f, n, names)


def is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def once(f: Frame, name: str) -> bool:
    """Whether the name is a tensor, and the same one in all of the function."""
    stored = sum(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in ast.walk(f.d.node))
    return isinstance(f.values.get(name), Tensor) and stored + any(p.name == name for p in f.d.params) == 1


def others(f: Frame, product: ast.Call, old: str, over: str) -> list[str]:
    """`v` of `dot(seen, v, over=t)`: it is looked at in the same way. Only those that are there before the first product, where the help says to write."""
    products = [c for c in ast.walk(f.d.node) if isinstance(c, ast.Call) and called(c) == "dot" and over in over_of(c)]
    names = dict.fromkeys(a.id for c in products for a in c.args[1:] if isinstance(a, ast.Name) and a.id != ast.unparse(product.args[1]))
    late = {n.id for n in ast.walk(f.d.node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.lineno >= start(f, product)}
    return [n for n in names if n not in late and once(f, n) and f.axes[old] in axes_of(f.values[n])]
