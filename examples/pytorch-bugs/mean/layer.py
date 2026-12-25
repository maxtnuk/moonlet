"""The mean over a vocabulary that is divided over two ranks, as label smoothing needs it."""

import torch.distributed as dist


def wrong(log_probs):
    return log_probs.mean(dim=-1)  # layer.py:7


def fixed(log_probs):
    total = log_probs.sum(dim=-1)
    dist.all_reduce(total)
    return total / (log_probs.shape[-1] * dist.get_world_size())


def piece(rank, log_probs):
    return {"log_probs": log_probs.chunk(2, dim=1)[rank]}
