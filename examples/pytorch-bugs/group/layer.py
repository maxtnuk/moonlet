"""A product on four ranks. Those that have different pieces of W are in a column, and add their parts of the sum."""

import torch.distributed as dist

adders = {}


def adder(name, group):
    """Made at the first call, and then kept by its name."""
    return adders.setdefault(name, lambda y: dist.all_reduce(y, group=group))


def wrong(a, W):
    rows, columns = groups()
    adder("sum", rows)
    y = a @ W
    adder("sum", columns)(y)
    return y


def fixed(a, W):
    rows, columns = groups()
    adder("sum of a row", rows)
    y = a @ W
    adder("sum of a column", columns)(y)
    return y


def groups():
    return [dist.new_subgroups_by_enumeration(ranks)[0] for ranks in ([[0, 1], [2, 3]], [[0, 2], [1, 3]])]


def piece(rank, a, W):
    return {"a": a.chunk(2, dim=1)[rank // 2], "W": W.chunk(2, dim=0)[rank // 2]}
