"""Runs the two functions of a folder on several ranks, and writes a log of each:

    torchrun --nproc-per-node 2 record.py bias      # or mean, order
    torchrun --nproc-per-node 4 record.py group
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from moonlet.torch import Log

folder = Path(__file__).parent / sys.argv[1]
sys.path.insert(0, str(folder))
from layer import fixed, piece, wrong

dist.init_process_group("gloo")
whole = {file.stem: torch.from_numpy(np.load(file)) for file in sorted((folder / "inputs").glob("*.npy"))}
mine = piece(dist.get_rank(), **whole)
for name, function in {"wrong": wrong, "fixed": fixed}.items():
    with torch.no_grad(), Log(folder / "logs" / name, cells=True) as log:
        log.call(function, **mine)
dist.destroy_process_group()
