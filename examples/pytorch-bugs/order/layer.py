"""A weight of two stacked matrices whose rows are divided over two ranks, and gathered before the product."""

import torch
import torch.distributed as dist


def wrong(x, w):
    return product(x, w, w.movedim(1, 0))


def fixed(x, w):
    return product(x, w, w)


def product(x, w, sent):
    got = torch.empty(2 * w.numel())
    dist.all_gather_into_tensor(got, sent.flatten())
    whole = torch.cat([part.view(w.shape) for part in got.chunk(2)], dim=1)
    return whole @ x.t()


def piece(rank, x, w):
    return {"x": x, "w": w.chunk(2, dim=1)[rank]}
