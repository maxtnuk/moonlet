import torch.distributed as dist


def broken(x, w, bias):
    y = x @ w + bias
    dist.all_reduce(y)
    return y


def fixed(x, w, bias):
    y = x @ w
    dist.all_reduce(y)
    return y + bias
