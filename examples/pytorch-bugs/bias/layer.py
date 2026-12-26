"""A product whose sum is divided over two ranks, and a bias."""

import torch.distributed as dist


def wrong(x, W, b):
    y = x @ W + b  # layer.py:7
    dist.all_reduce(y)
    return y


def fixed(x, W, b):
    y = x @ W
    dist.all_reduce(y)
    return y + b


def forgotten(x, W, b):
    y = x @ W  # layer.py:19
    return y + b


def piece(rank, x, W, b):
    return {"x": x.chunk(2, dim=1)[rank], "W": W.chunk(2, dim=0)[rank], "b": b}
