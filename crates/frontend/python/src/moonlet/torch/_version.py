"""Which PyTorch this works with."""

from __future__ import annotations

try:
    import torch
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("`moonlet.torch` needs PyTorch: `pip install torch`", name=e.name) from e

FIRST, LAST = (2, 14), (2, 16)
"""The versions that this was tested with. It uses parts of PyTorch that are not public, so another version can be recorded wrongly."""


def _check_version(version: str) -> None:
    numbers = tuple(int(n) for n in version.split(".")[:2])
    if not FIRST <= numbers <= LAST:
        first, last = (".".join(map(str, v)) for v in (FIRST, LAST))
        raise ImportError(
            f"`moonlet.torch` works with PyTorch {first} to {last}, and this is {version}. It needs `TorchDispatchMode`, the operations `c10d` and "
            "`_c10d_functional`, `Work.unbox`, `ProcessGroup.unbox` and the method `op` of the script class `ReduceOp` as they are there"
        )


_check_version(torch.__version__)
