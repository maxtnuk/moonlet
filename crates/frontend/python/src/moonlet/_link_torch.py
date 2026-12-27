"""Communicates with `torch.distributed` and takes the time, for `Link.measure`."""

import atexit
import os
import time
from collections.abc import Callable, Sequence
from statistics import median

try:
    import torch
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("`Link.measure` needs PyTorch: `pip install torch`", name=e.name) from e

import torch.distributed as dist

from ._measure import link

__all__ = ["measured"]

ROUNDS = 7
ROW = 16
"""Communications one after the other, as in the layers of a model. The first also waits until the other devices begin, so it is not counted:
alone, 64 KiB between two GPUs seemed to take 84 µs, and in a row 19 µs, as in a layer."""


def measured(ranks: Sequence[int] | None) -> tuple[float, float]:
    device = _device()
    size = dist.get_world_size()
    chosen = list(range(size) if ranks is None else ranks)
    if len(set(chosen)) != len(chosen) or not set(chosen) <= set(range(size)):
        raise ValueError(f"`ranks` has to have different numbers from 0 to {size - 1}, not `{chosen}`")
    if len(chosen) < 2:
        raise ValueError(f"a link is between at least two ranks, not {len(chosen)}: `torchrun --nproc-per-node 2` starts two on a computer")
    # every rank has to make the group, also those that are not in it
    group = dist.new_group(chosen)
    inside = dist.get_rank() in chosen
    found = link(Group(group, len(chosen), device)) if inside else (0.0, 0.0)
    if inside:
        dist.destroy_process_group(group)
    # the largest one, because the others gave zeros
    answer = torch.tensor(found, device=device, dtype=torch.float64)
    dist.all_reduce(answer, op=dist.ReduceOp.MAX)
    bw, latency = answer.tolist()
    return bw, latency


def _device() -> torch.device:
    """The device of this process, which can communicate with the others afterwards."""
    if not dist.is_initialized():
        _start()
    backends = dist.get_backend_config()
    if "cuda:nccl" in backends:
        return torch.device("cuda", torch.cuda.current_device())
    # Gloo takes tensors of a GPU too, but sends them through the CPU
    if "cpu:gloo" in backends:
        return torch.device("cpu")
    raise ValueError(f"`Link.measure` can use NCCL and Gloo, not `{backends}`")


def _start() -> None:
    if "RANK" not in os.environ or "MASTER_ADDR" not in os.environ:
        raise RuntimeError("`Link.measure` needs a process for each device: `torchrun --nproc-per-node 2 program.py` starts two")
    cuda = torch.cuda.is_available()
    if cuda:
        local, gpus = int(os.environ.get("LOCAL_RANK", "0")), torch.cuda.device_count()
        if local >= gpus:
            raise RuntimeError(f"PyTorch finds {gpus} GPUs on this computer, so there is none for process {local}: start {gpus} processes")
        torch.cuda.set_device(local)
    dist.init_process_group("nccl" if cuda else "gloo")
    # not closed after each measurement: with a new group for each, the second one waited forever
    atexit.register(_close)


def _close() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


class Group:
    def __init__(self, group: dist.ProcessGroup, size: int, device: torch.device) -> None:
        self._group, self.size, self._device = group, size, device
        self._busy = 2
        self._long = torch.rand(4096, 4096, device=device) if device.type == "cuda" else None

    def seconds(self, kind: str, given: int) -> float:
        cells = max(1, given // 4)
        x = torch.zeros(cells, device=self._device)
        if kind == "all_reduce":
            run = lambda: dist.all_reduce(x, group=self._group)
        else:
            whole = torch.empty(self.size * cells, device=self._device)
            run = lambda: dist.all_gather_into_tensor(whole, x, group=self._group)
        # the first one makes the connections
        run()
        row = self._row_cpu if self._long is None else self._row_gpu
        return self._slowest(median(row(run) for _ in range(ROUNDS))) / ROW

    def _row_cpu(self, run: Callable[[], object]) -> float:
        run()
        begin = time.perf_counter()
        for _ in range(ROW):
            run()
        return time.perf_counter() - begin

    def _row_gpu(self, run: Callable[[], object]) -> float:
        """Seconds by the clock of the GPU. It has to be busy until all is given to it, or this would be the time of Python."""
        long = self._long
        assert long is not None
        while True:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            stream = torch.cuda.current_stream(self._device)
            for _ in range(self._busy):
                torch.mm(long, long)
            run()
            begin.record(stream)
            for _ in range(ROW):
                run()
            end.record(stream)
            late = begin.query()
            end.synchronize()
            # all ranks have to repeat it, or none
            if not self._slowest(float(late)):
                return begin.elapsed_time(end) / 1e3
            if self._busy >= 512:
                raise RuntimeError("this computer gives the GPUs their operations too slowly to measure the link: close other programs")
            self._busy *= 2

    def _slowest(self, number: float) -> float:
        """The largest one of all ranks."""
        t = torch.tensor(number, device=self._device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self._group)
        return t.item()
