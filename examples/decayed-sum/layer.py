"""The layer on two ranks, each with half of h, recorded for `Plan.follow`.

    torchrun --nproc-per-node 2 layer.py run/right
    torchrun --nproc-per-node 2 layer.py run/no-reduce     # a mistake
"""

import sys

import torch
import torch.distributed as dist
from decayed import decayed

from moonlet.torch import Recorder


def layer(x, up, rate, down, reduce):
    y = decayed(x @ up.T, rate) @ down.T
    if reduce:
        dist.all_reduce(y)
    return y


dist.init_process_group("gloo")
torch.manual_seed(0)
x, up, rate, down = torch.randn(8, 4), torch.randn(6, 4), torch.rand(6), torch.randn(4, 6)
mine = slice(3 * dist.get_rank(), 3 * dist.get_rank() + 3)

folder = sys.argv[1]
with Recorder(folder, cells=True, ops={"decayed_sum": decayed}) as rec:
    y = rec.call(layer, x, up[mine], rate[mine], down[:, mine], reduce=folder != "run/no-reduce")

if dist.get_rank() == 0:
    print("as on one rank:", torch.allclose(y, layer(x, up, rate, down, reduce=False), atol=1e-5))
dist.destroy_process_group()
