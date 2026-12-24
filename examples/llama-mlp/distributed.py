"""The MLP on two ranks, each with half of ffn, as `two-chips.place.moonlet` says, with a log for `moonlet follow`.

    torchrun --nproc-per-node 2 distributed.py logs/right
    torchrun --nproc-per-node 2 distributed.py logs/no-reduce     # or logs/first-half: two mistakes
"""

import sys

import torch
import torch.distributed as dist
from mlp import FFN, example
from torch.nn import functional as F

from moonlet.torch import Log


def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y


dist.init_process_group("gloo")
half, first = FFN // 2, 0 if sys.argv[1] == "logs/first-half" else dist.get_rank() * FFN // 2
whole, x = example()
# a Linear has its weight as {out, in}
gate, up = (p.weight[first : first + half] for p in (whole.gate_proj, whole.up_proj))
down = whole.down_proj.weight[:, first : first + half]

folder = sys.argv[1]
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")

if dist.get_rank() == 0:
    print("as the whole module:", torch.allclose(y, whole(x), atol=1e-6))
dist.destroy_process_group()
