"""Tensors of PyTorch that stand for others: a `DTensor`, of which this rank has a piece, and what a collective will give.

A `DTensor` with 5 rows, as `Shard(0)` over 2 ranks, is the rows 0 to 2 on rank 0 and the rows 3 and 4 on rank 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.tensor import DTensor


class Place(NamedTuple):
    """Where a piece is."""

    start: list[int]
    """The place of its first cell in the whole tensor."""
    whole: list[int]
    """The shape of the tensor of which it is a piece. Empty if the program does not say it."""


def stand_for_others(types: Sequence[type]) -> bool:
    """Whether this is an operation on `DTensor`s. PyTorch does it with operations on other tensors, and waits for a collective before them."""
    return any(issubclass(t, (DTensor, AsyncCollectiveTensor)) for t in types)


def only_shapes(types: Sequence[type]) -> bool:
    """Whether this is an operation on tensors without cells, with which PyTorch finds out the shapes of a `DTensor`."""
    return any(issubclass(t, FakeTensor) for t in types)


def mine(t: torch.Tensor) -> torch.Tensor:
    """The tensor with the cells that this rank has."""
    if isinstance(t, DTensor):
        t = t._local_tensor
    return t.elem if isinstance(t, AsyncCollectiveTensor) else t


def place(t: DTensor) -> Place | str:
    """Where the piece of this rank is, or why it is no piece that a first cell can describe. An empty piece begins behind the last cell."""
    if any(p.is_partial() for p in t.placements):
        return "it is a part of a sum (`Partial`)"
    at = t.device_mesh.get_coordinate()
    if at is None:
        return "this rank is not in its mesh"
    cells: list[Sequence[int]] = [range(n) for n in t.shape]
    for p, k, n in zip(t.placements, at, t.device_mesh.shape, strict=True):
        if p.is_replicate():
            continue
        if not hasattr(p, "dim"):
            return f"moonlet does not know `{p}`"
        # 8 rows, split_factor=2, 2 ranks: the groups 0 1 2 3 and 4 5 6 7, of which rank 0 has 0 1 and 4 5
        groups = _chunks(cells[p.dim], int(getattr(p, "split_factor", 1)))
        parts = [_chunks(g, n)[k] for g in groups]
        cells[p.dim] = parts[0] if len(parts) == 1 else [i for part in parts for i in part]
    if [len(c) for c in cells] != list(t._local_tensor.shape):
        return f"its piece has the shape `{list(t._local_tensor.shape)}`, and PyTorch would divide it into others"
    if any(len(c) and c[-1] - c[0] != len(c) - 1 for c in cells):
        return "its piece has cells that are not next to one another"
    return Place([c[0] if len(c) else n for c, n in zip(cells, t.shape, strict=True)], list(t.shape))


def said(name: str, piece: Sequence[int], start: Sequence[int] | None, whole: Sequence[int]) -> Place:
    """A place that the program writes, which can be wrong, while that of a `DTensor` cannot."""
    if start is None:
        raise ValueError(f"`{name}`: `whole={list(whole)}` also needs `start=`, the cell of the whole at which this piece begins")
    if not len(start) == len(whole) == len(piece):
        given = f"`start={list(start)}` has {len(start)}, and `whole={list(whole)}` has {len(whole)}"
        raise ValueError(f"`{name}`: the tensor has {len(piece)} dimensions, {given}")
    for k, (a, n, all_) in enumerate(zip(start, piece, whole, strict=True)):
        if a < 0 or a + n > all_:
            help_ = "" if a < 0 else ". Leave `whole=` out if the piece has padding"
            raise ValueError(f"`{name}`: in dimension {k}, {n} cells from {a} on are not in a whole of {all_}{help_}")
    return Place(list(start), list(whole))


def _chunks(cells: Sequence[int], n: int) -> list[Sequence[int]]:
    """As `torch.chunk`, and with empty ones at the end: 5 cells for 4 ranks are 2, 2, 1 and 0."""
    size = max(1, -(-len(cells) // n))
    return [cells[k * size : (k + 1) * size] for k in range(n)]
