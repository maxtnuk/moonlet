"""A sum in which older tokens count less, for all tokens at once, and inputs with which `check.py` compares it with a model."""

import torch


def decayed(x, rate):
    """`y[t] = rate * y[t - 1] + x[t]`"""
    t = torch.arange(len(x))
    ages = (t[:, None] - t).clamp(min=0)
    weights = (rate[:, None, None] ** ages).tril()
    return (weights @ x.T[..., None])[..., 0].T


def example():
    return decayed, (torch.randn(8, 6), torch.rand(6))
