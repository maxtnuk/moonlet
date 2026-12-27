"""What to write instead of an operation that moonlet does not have."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from math import prod

from . import _native
from ._words import codes, near

_PRODUCT = "write `dot(x, w, over=…)` with the axis to sum over, and `dot` from `moonlet.ops`"
_REGROUPED = (
    "write `flatten(x, (a, b), to=c)` to make one axis of several, or `unflatten(x, c, to=(a, b), sizes=(4, ...))` for several of one, "
    "with both from `moonlet.ops`"
)
_JOINED = "write `join((x, y), (a, b), to=c)` with the axis of each, and `join` from `moonlet.ops`"
_ORDER = "leave it out: axes have names here, and their order says nothing"
_ELSEWHERE = {
    **dict.fromkeys(("bmm", "inner", "matmul", "mm", "mv", "tensordot"), _PRODUCT),
    **dict.fromkeys(("reshape", "view"), _REGROUPED),
    **dict.fromkeys(("cat", "concat", "concatenate"), _JOINED),
    **dict.fromkeys(("T", "mT", "movedim", "permute", "swapaxes", "transpose"), _ORDER),
    "mean": "write `sum(x, over=…) / n`, with `sum` from `moonlet.ops`, and with the size of the axis as a setting `n: int`",
}
"""What the operations of a model are instead of functions of PyTorch and NumPy."""


def elsewhere(name: str) -> tuple[str, ...]:
    return (_ELSEWHERE[name],) if name in _ELSEWHERE else ()


def regrouped(x: str, axes: Sequence[tuple[str, int]], shape: Sequence[int]) -> tuple[str, ...]:
    """Help for `x.reshape(shape)` with the names of the axes, if just one group of axes becomes one axis, or one axis becomes several.

    `regrouped("y", [("tok", 5), ("head", 2), ("hd", 4)], [5, 8])` is about `head` and `hd`. Otherwise it is empty: what was meant is not known then.
    """
    sizes, into = [n for _, n in axes], list(shape)
    if into.count(-1) == 1 and (rest := -prod(into)):
        into[into.index(-1)] = prod(sizes) // rest
    # an axis of 1 can belong to either side of it
    if prod(sizes) != prod(into) or min((*sizes, *into), default=0) < 2:
        return ()
    groups: list[tuple[list[str], list[int]]] = []
    i = j = 0
    while i < len(sizes):
        a, b = i + 1, j + 1
        while (m := prod(sizes[i:a])) != (n := prod(into[j:b])):
            a, b = (a + 1, b) if m < n else (a, b + 1)
        if (a - i, b - j) != (1, 1):
            groups.append(([name for name, _ in axes[i:a]], into[j:b]))
        i, j = a, b
    match groups:
        case [(names, [_])]:
            all = f"({', '.join(names)})"
            return (
                f"leave it out if the next step sums over {codes(names, ' and ')}: `dot({x}, …, over={all})` does that at once",
                f"or write `flatten({x}, {all}, to=…)` to make one axis of them, with `flatten` from `moonlet.ops`",
            )
        case [([name], parts)]:
            return (
                f"write `unflatten({x}, {name}, to=({', '.join('…' for _ in parts)}), sizes=({', '.join(map(str, parts))}))`, with `unflatten` from `moonlet.ops`",
            )
    return ()


def has_formula(name: str) -> bool:
    """Whether `own_operation` says what to write."""
    return name in _ELSEWHERE or any(name == f for f, *_ in _native.formulas())


def operation(name: str, values: Sequence[str] = ("x",), axes: Sequence[str] = (), numbers: Sequence[str] = ()) -> str:
    """How to define an operation that a device program computes. That each axis is whole is never wrong."""
    shape = f"{{{', '.join(('*rest', *axes))}}}"
    quoted = ", ".join(f'"{a}"' for a in axes)
    rules = f"(whole={quoted if len(axes) == 1 else f'({quoted})'})" if axes else ""
    inputs = [*(f"{v}: {shape}" for v in values), *(("*", *numbers) if numbers else ())]
    return f"`@op{rules}` above `def {name}[{shape[1:-1]}]({', '.join(inputs)}) -> {shape}: ...`"


def own_operation(name: str, over: bool = False) -> tuple[str, ...]:
    """Help for somebody who calls an operation that moonlet does not have. `over`: the call names an axis."""
    if name in _ELSEWHERE:
        return elsewhere(name)
    head = f"def {name}(x: {{...}}) -> {{...}}: return"
    if found := next((f for f in _native.formulas() if f[0] == name), None):
        _, formula, only = found
        used = ", ".join(sorted({*re.findall(r"(\w+)\(", formula)}))
        needs = f"`from moonlet.ops import {used}`, and " if used else ""
        return (f"write it as a function: {needs}`{head} {formula}`", *([only] if only else []))
    return (
        f"write it as a function, with a formula of the operations that there are: `{head} …`",
        f"only if a device program of yours computes it: `from moonlet.ops import op`, and {operation(name, axes=['over'] if over else [])}",
    )


def no_operation(name: str, all: Iterable[str], over: bool = False) -> tuple[str, ...]:
    """Help for a name that is not among `all`. For `gelu`, a name like it would be another computation."""
    like = () if name in _ELSEWHERE or _native.is_another(name) else near(name, all)
    return (*like, *own_operation(name, over))


def no_instruction(name: str) -> tuple[str, ...]:
    """Help for somebody whose plan has an instruction that does not exist."""
    if name in ("dot", "mm", "bmm", "einsum", "tensordot"):
        return (f"a plan calls it `matmul`, with `contract=` for the axes to sum over: write `matmul` in place of `{name}`",)
    if not _native.is_another(name) and (like := near(name, (n for n, *_ in _native.operations() if not _native.op_line(n)))):
        return like
    return ("change the model in place of the plan, and compile it again", *own_operation(name))
