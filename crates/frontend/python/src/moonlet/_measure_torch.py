"""Runs single operations on a GPU with PyTorch and takes the time, for `Hardware.measure`. Only random numbers are computed with."""

from __future__ import annotations

import time
from collections.abc import Callable
from statistics import median

try:
    import torch
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("`Hardware.measure` needs PyTorch: `pip install torch`", name=e.name) from e

from torch.nn import functional as F

from ._measure import Speeds, speeds
from .errors import codes

__all__ = ["measured"]

DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32, "f64": torch.float64}
ROUNDS = 9
MANY = 300
"""How many short operations are given to the GPU in a row. It takes about a thousand before the program has to wait."""

ON_ONE: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "softmax": lambda x: torch.softmax(x, -1),
    "silu": F.silu,
    "rmsnorm": lambda x: F.rms_norm(x, x.shape[-1:], eps=1e-5),
    "reciprocal": torch.reciprocal,
    "sqrt": torch.sqrt,
    "exp": torch.exp,
    "log": torch.log,
    "erf": torch.erf,
    "cos": torch.cos,
    "sin": torch.sin,
    "copy": torch.clone,
}
ACROSS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"softmax": lambda x: torch.softmax(x, 0)}
ON_TWO: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "matmul": torch.mm,
    "add": torch.add,
    "mul": torch.mul,
    "div": torch.div,
    "join": lambda a, b: torch.cat((a, b)),
}


def measured(device: str, dtype: str, day: str) -> Speeds:
    gpu = Gpu(device, dtype)
    try:
        return speeds(gpu, dtype, day)
    except torch.OutOfMemoryError as e:
        raise RuntimeError(f"another program took the free memory of {gpu.name} meanwhile: close it, and measure again") from e
    finally:
        # or other programs could not have the memory that PyTorch keeps for later
        torch.cuda.empty_cache()


class Gpu:
    def __init__(self, device: str, dtype: str) -> None:
        if dtype not in DTYPES:
            raise ValueError(f"`dtype` has to be one of {codes(DTYPES)}, not `{dtype}`")
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError(f'only a GPU can be measured, as `"cuda"` or `"cuda:1"`, not `{device}`')
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"PyTorch {torch.__version__} finds no GPU here. Install one that is built for your GPU, or measure elsewhere"
            )
        if (self._device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"there is no `{device}`: PyTorch finds {torch.cuda.device_count()} GPUs, counted from 0")
        self._dtype = DTYPES[dtype]
        self.name = torch.cuda.get_device_name(self._device)
        self.program = f"PyTorch {torch.__version__}"
        self.cell = self._dtype.itemsize
        self._stream = torch.cuda.current_stream(self._device)
        self._busy = 1

    def free(self) -> int:
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(self._device)[0]

    def warm(self, n: int) -> None:
        x = self._random(n, n)
        end = time.monotonic() + 2
        while time.monotonic() < end:
            torch.mm(x, x)
            self._stream.synchronize()

    def seconds(self, kind: str, *shape: int) -> float:
        run = self._operation(kind, shape if len(shape) > 1 else shape * 2)
        self._took(run, 1)
        return median(self._took(run, 1)[0] for _ in range(ROUNDS))

    def across(self, kind: str, *shape: int) -> float:
        a, run = self._random(*shape), ACROSS[kind]
        self._took(lambda: run(a), 1)
        return median(self._took(lambda: run(a), 1)[0] for _ in range(ROUNDS))

    def short(self, kind: str, n: int) -> float:
        """Python needs longer to give the GPU such an operation than the GPU to do it. So the GPU has to be busy meanwhile, or this would be
        the time of Python."""
        run, long = self._operation(kind, (16, 16)), self._operation("matmul", (n, n))
        self._took(run, 1)
        found = []
        while len(found) < ROUNDS:
            for _ in range(self._busy):
                long()
            took, waited = self._took(run, MANY)
            if waited:
                found.append(took / MANY)
            elif self._busy < 512:
                self._busy *= 2
            else:
                raise RuntimeError("this computer gives the GPU its operations too slowly to measure the short ones: close other programs")
        return median(found)

    def _took(self, run: Callable[[], object], times: int) -> tuple[float, bool]:
        """Seconds of the operations by the clock of the GPU, and whether all were given to it before it began."""
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(self._stream)
        for _ in range(times):
            run()
        end.record(self._stream)
        waited = not begin.query()
        end.synchronize()
        return begin.elapsed_time(end) / 1e3, waited

    def _operation(self, kind: str, shape: tuple[int, ...]) -> Callable[[], object]:
        a = self._random(*shape)
        if one := ON_ONE.get(kind):
            return lambda: one(a)
        two, b = ON_TWO[kind], self._random(*shape)
        return lambda: two(a, b)

    def _random(self, *shape: int) -> torch.Tensor:
        """Between 0 and 1, so that they have roots and logarithms. The program's own random numbers stay as they are."""
        return torch.rand(shape, device=self._device, dtype=self._dtype, generator=torch.Generator(self._device).manual_seed(0))
