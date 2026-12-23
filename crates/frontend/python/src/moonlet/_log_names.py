"""Which input of the system a tensor of a PyTorch program is, from a table that its author writes.

    {"layers.{layer}.mlp.up_proj.weight": "layers_mlp_up"}

says that `layers.7.mlp.up_proj.weight` is `layers_mlp_up@7`: a system has an `@` before the number of a layer. This module needs no PyTorch.
"""

import re
from collections.abc import Iterable, Mapping
from typing import NamedTuple


class Name(NamedTuple):
    """An input of the system, and its axes in the order of the tensor if the table has them."""

    name: str
    axes: tuple[str, ...] | None = None


_HOLE = re.compile(r"\{(\w+)\}")
_INPUT = re.compile(r"([^\s\[\]]+)(?:\[([^\[\]]*)\])?")


def plain(name: str) -> str:
    """As a line of the log and a file can have it. The key of a dictionary could be anything."""
    return re.sub(r"[\s/\\]", "_", name)


class Table:
    """`{layer}` on the left is any number. On the right it is the same number, or `@` and the number if it is not written there."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self._rows = {left: (self._pattern(left), self._input(left, right)) for left, right in names.items()}

    @staticmethod
    def _pattern(left: str) -> re.Pattern[str]:
        seen: set[str] = set()
        parts = _HOLE.split(left)
        for k in range(1, len(parts), 2):
            parts[k], new = (f"(?P={parts[k]})" if parts[k] in seen else f"(?P<{parts[k]}>[0-9]+)"), parts[k]
            seen.add(new)
        parts[::2] = [re.escape(p) for p in parts[::2]]
        return re.compile("".join(parts))

    @staticmethod
    def _input(left: str, right: str) -> Name:
        given = list(dict.fromkeys(_HOLE.findall(left)))
        m = _INPUT.fullmatch(right)
        if m is None:
            raise ValueError(
                f'names: {left!r} is {right!r}, and not the name of an input, or a name with its axes such as "up[ffn, hidden]"'
            )
        name, axes = m[1], m[2]
        used = _HOLE.findall(name)
        if new := [h for h in used if h not in given]:
            raise ValueError(f"names: {{{new[0]}}} is in {right!r} and not in {left!r}")
        if left_out := [h for h in given if h not in used]:
            if len(given) > 1:
                raise ValueError(
                    f"names: {right!r} does not say where the number {{{left_out[0]}}} of {left!r} is, such as {name}@{{{left_out[0]}}}"
                )
            name += f"@{{{left_out[0]}}}"
        return Name(name, None if axes is None else tuple(a.strip() for a in axes.split(",") if a.strip()))

    def of(self, own: str) -> Name | None:
        """The input that the table says for this name, if it has one."""
        found = [(left, m.groupdict(), to) for left, (pattern, to) in self._rows.items() if (m := pattern.fullmatch(own))]
        if len(found) > 1:
            raise ValueError(f"names: {own} is both {found[0][0]!r} and {found[1][0]!r}")
        if not found:
            return None
        _, numbers, to = found[0]
        return to._replace(name=_HOLE.sub(lambda h: numbers[h[1]], to.name))

    def without(self, own: Iterable[str]) -> list[str]:
        """The rows that are about none of these names."""
        all_ = list(own)
        return [left for left, (pattern, _) in self._rows.items() if not any(pattern.fullmatch(o) for o in all_)]
