"""A product on two chips, as `../matmul-2-chips.system.moonlet` says, recorded for `Plan.follow`.

    torchrun --nproc-per-node 2 matmul.py right
    torchrun --nproc-per-node 2 matmul.py twice
"""

import sys

import torch
import torch.distributed as dist

from moonlet.torch import Recorder

dist.init_process_group("gloo")
rank = dist.get_rank()
torch.manual_seed(1)
mine = slice(2 * rank, 2 * rank + 2)
x = torch.randn(8, 4, dtype=torch.float64)[:, mine]
W = torch.randn(4, 16, dtype=torch.float64)[mine]

with Recorder(sys.argv[1]) as rec:
    rec.input("x", x, start=[0, 2 * rank])
    rec.input("W", W, start=[2 * rank, 0])
    y = x @ W
    dist.all_reduce(y)
    if sys.argv[1] == "twice":
        dist.all_reduce(y)
    rec.result(y)

dist.destroy_process_group()
