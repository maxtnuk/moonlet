"""The MLP on two ranks, which compares its own run with the plan: torchrun --nproc-per-node 2 compare_itself.py"""

import torch.distributed as dist
from mlp import FFN, example
from plan import placement
from torch.nn import functional as F

from moonlet.placement import compile
from moonlet.torch import Log


def mlp(x, gate, up, down):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    dist.all_reduce(y)
    return y


dist.init_process_group("gloo")
rank, half = dist.get_rank(), FFN // 2
module, x = example()
gate, up, down = (p.weight.detach() for p in (module.gate_proj, module.up_proj, module.down_proj))
own = slice(rank * half, rank * half + half)

with Log("logs/itself", cells=True) as log:
    log.call(mlp, x, gate[own], up[own], down[:, own])

dist.barrier()  # until all ranks have closed their logs
if rank == 0:
    whole = {"x": x.numpy(), "gate": gate.numpy(), "up": up.numpy(), "down": down.numpy()}
    answer = compile(placement).follow(log, inputs=whole)
    print(answer)
    assert answer
dist.destroy_process_group()
