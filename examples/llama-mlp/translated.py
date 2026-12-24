"""Which weight of `mlp.py` is which input of `mlp.logical.moonlet`, for `skills/pytorch-to-moonlet/scripts/check.py`."""

import torch
from mlp import HIDDEN, TOK, Mlp


def example():
    return Mlp(), torch.randn(TOK, HIDDEN)


names = {"gate_proj.weight": "gate", "up_proj.weight": "up", "down_proj.weight": "down"}
