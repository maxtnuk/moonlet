"""The MLP on 2, 4 and 8 ranks, compared with the plan without any of the devices.

    python dry.py
    python dry.py no-reduce     # with a mistake
"""

import sys

import torch.distributed as dist
from mlp import FFN, example
from plan import model
from torch.nn import functional as F

from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.torch import Recorder, dry_run


def mlp(x, gate, up, down):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if "no-reduce" not in sys.argv:
        dist.all_reduce(y)
    return y


# with 4 ranks a piece of `gate` is 4 × 4, and nothing else says which axis is which
names = {"gate": "gate[ffn, hidden]", "up": "up[ffn, hidden]", "down": "down[hidden, ffn]"}


def main():
    dist.init_process_group("gloo")
    rank, ranks = dist.get_rank(), dist.get_world_size()
    own = slice(rank * FFN // ranks, (rank + 1) * FFN // ranks)
    module, x = example()
    gate, up, down = (p.weight.detach() for p in (module.gate_proj, module.up_proj, module.down_proj))
    with Recorder(f"run/dry-{ranks}", names=names) as rec:
        rec.call(mlp, x, gate[own], up[own], down[:, own])


for ranks in (2, 4, 8):
    dry_run(main, ranks)
    chips = Topology("chip").group("node", ranks, "nvswitch")
    plan = Placement(model, chips, {"chip": "ffn"}).compile()
    answer = plan.follow(f"run/dry-{ranks}")
    print(f"{ranks} ranks: {answer.kind}")
    if answer.kind != "matches if":
        sys.exit(str(answer))
