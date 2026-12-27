"""Attention and an MLP on two ranks, each with half of the heads and half of ffn, recorded for `Plan.follow`.

    torchrun --nproc-per-node 2 attention.py run/attention
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from moonlet.torch import Recorder

TOK, HIDDEN, HEADS, HD, FFN = 5, 8, 4, 3, 20


class Layer(nn.Module):
    def __init__(self, ranks):
        super().__init__()
        self.ranks = ranks
        self.q_proj = nn.Linear(HIDDEN, HEADS * HD // ranks, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HEADS * HD // ranks, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HEADS * HD // ranks, bias=False)
        self.o_proj = nn.Linear(HEADS * HD // ranks, HIDDEN, bias=False)
        self.up_proj = nn.Linear(HIDDEN, FFN // ranks, bias=False)
        self.down_proj = nn.Linear(FFN // ranks, HIDDEN, bias=False)

    def add_up(self, y):
        if self.ranks > 1:
            dist.all_reduce(y)
        return y

    def attention(self, x):
        tok, heads = x.shape[0], HEADS // self.ranks
        q = self.q_proj(x).view(tok, heads, HD).transpose(0, 1)
        k = self.k_proj(x).view(tok, heads, HD).transpose(0, 1)
        v = self.v_proj(x).view(tok, heads, HD).transpose(0, 1)
        scores = q @ k.transpose(1, 2) / math.sqrt(HD)
        later = torch.ones(tok, tok, dtype=torch.bool).triu(1)
        seen = F.softmax(scores.masked_fill(later, -math.inf), dim=-1)
        y = (seen @ v).transpose(0, 1).reshape(tok, heads * HD)
        return self.add_up(self.o_proj(y))

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.add_up(self.down_proj(F.silu(self.up_proj(x))))


# each weight of the module, and the input of the plan with its axes
names = {
    "q_proj.weight": "p_q[head·hd, hidden]",
    "k_proj.weight": "p_k[head·hd, hidden]",
    "v_proj.weight": "p_v[head·hd, hidden]",
    "o_proj.weight": "p_o[hidden, head·hd]",
    "up_proj.weight": "p_up[ffn, hidden]",
    "down_proj.weight": "p_down[hidden, ffn]",
}


def save_whole(layer, x):
    """The undivided weights with the axes of the plan, for `inputs=`."""
    folder = Path("attention_inputs")
    folder.mkdir(exist_ok=True)
    np.save(folder / "x.npy", x)
    for name, weight in layer.named_parameters():
        if name[:2] in ("q_", "k_", "v_"):
            weight = weight.unflatten(0, (HEADS, HD))
        elif name[:2] == "o_":
            weight = weight.unflatten(1, (HEADS, HD))
        np.save(folder / f"p_{name.removesuffix('_proj.weight')}.npy", weight.detach())


if __name__ == "__main__":
    dist.init_process_group("gloo")
    rank, ranks = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(1)
    whole, x = Layer(1), torch.randn(TOK, HIDDEN)

    mine = Layer(ranks)
    cut = {name: 1 if name[:2] in ("o_", "do") else 0 for name in names}
    mine.load_state_dict({name: w.chunk(ranks, cut[name])[rank] for name, w in whole.state_dict().items()})
    with torch.no_grad(), Recorder(sys.argv[1], mine, names=names, cells=True):
        y = mine(x)

    if rank == 0:
        save_whole(whole, x)
        print("as the whole module:", torch.allclose(y, whole(x), atol=1e-6))
    dist.destroy_process_group()
