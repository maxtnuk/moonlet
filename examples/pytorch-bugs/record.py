"""Runs the functions of a folder on several ranks, and records each:

    torchrun --nproc-per-node 2 record.py bias      # or mean, order
    torchrun --nproc-per-node 4 record.py group
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from moonlet.torch import Recorder

folder = Path(__file__).parent / sys.argv[1]
sys.path.insert(0, str(folder))
import layer

dist.init_process_group("gloo")
whole = {file.stem: torch.from_numpy(np.load(file)) for file in sorted((folder / "inputs").glob("*.npy"))}
mine = layer.piece(dist.get_rank(), **whole)
for name in (n for n in ("wrong", "fixed", "forgotten") if hasattr(layer, n)):
    with torch.no_grad(), Recorder(folder / "run" / name, cells=True) as rec:
        rec.call(getattr(layer, name), **mine)
dist.destroy_process_group()
