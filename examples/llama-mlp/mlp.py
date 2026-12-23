"""The MLP of a Llama layer in plain PyTorch, small and with random weights.

    python mlp.py

writes the weights, an input and the result to `inputs/` and `expected.npy`.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TOK, HIDDEN, FFN = 6, 4, 16


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def example():
    """The same module and input every time."""
    torch.manual_seed(1)
    return Mlp(), torch.randn(TOK, HIDDEN)


if __name__ == "__main__":
    mlp, x = example()
    Path("inputs").mkdir(exist_ok=True)
    with torch.no_grad():
        np.save("inputs/x.npy", x)
        for name, weight in mlp.named_parameters():
            np.save(f"inputs/{name.removesuffix('_proj.weight')}.npy", weight)
        np.save("expected.npy", mlp(x))
