"""torchrun --nproc-per-node 2 record.py: records both layers, and writes the inputs."""

from pathlib import Path

import layers
import numpy as np
import torch
import torch.distributed as dist

from moonlet.torch import Recorder

dist.init_process_group("gloo")
rank = dist.get_rank()
torch.manual_seed(0)
x, w, bias = torch.randn(5, 6), torch.randn(6, 4), torch.randn(4)
if rank == 0:
    Path("inputs").mkdir(exist_ok=True)
    for name, tensor in {"x": x, "w": w, "bias": bias}.items():
        np.save(f"inputs/{name}.npy", tensor)
for layer in (layers.broken, layers.fixed):
    with torch.no_grad(), Recorder(f"run/{layer.__name__}", cells=True) as rec:
        rec.call(layer, x.chunk(2, 1)[rank].clone(), w.chunk(2, 0)[rank].clone(), bias)
dist.destroy_process_group()
