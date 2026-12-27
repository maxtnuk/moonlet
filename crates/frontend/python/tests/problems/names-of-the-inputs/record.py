"""torchrun --nproc-per-node 2 record.py: records the layer and writes the inputs."""

from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from moonlet.torch import Recorder


def mlp(x, up_proj, down_proj):
    y = F.linear(F.silu(F.linear(x, up_proj)), down_proj)
    dist.all_reduce(y)
    return y


dist.init_process_group("gloo")
rank = dist.get_rank()
torch.manual_seed(0)
x, up, down = torch.randn(6, 6), torch.randn(8, 6), torch.randn(6, 8)
if rank == 0:
    Path("inputs").mkdir(exist_ok=True)
    for name, tensor in {"x": x, "up": up, "down": down}.items():
        np.save(f"inputs/{name}.npy", tensor)
names = {"down_proj": "down", "up_proj": "up", "x": "x[tok, hidden]"}
for folder, said in (("run/broken", None), ("run/fixed", names)):
    with torch.no_grad(), Recorder(folder, names=said, cells=True) as rec:
        rec.call(mlp, x, up.chunk(2, 0)[rank].clone(), down.chunk(2, 1)[rank].clone())
dist.destroy_process_group()
