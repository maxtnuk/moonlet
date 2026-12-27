"""The numbers that the recording has for tensors and for their memory."""

from __future__ import annotations

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.weak import WeakIdKeyDictionary


class Tensors:
    """All references are weak, so that nothing lives longer because of the recording. A tensor that is made later never gets the number of one that is
    gone."""

    def __init__(self) -> None:
        self._numbers = WeakIdKeyDictionary()
        self._next = 0
        self._memories: dict[int, tuple[StorageWeakRef, int]] = {}
        self._next_memory = 0
        self._full = 1000

    def text(self, t: torch.Tensor, made: bool = False) -> str:
        """`%2`, and its element type, shape and memory where these are new. `made`: by the operation that is written, which can also give a
        tensor another shape."""
        now = f"{str(t.dtype).removeprefix('torch.')}[{','.join(map(str, t.shape))}]&{self._memory(t)}"
        cells = (t.storage_offset(), t.stride()) if t.layout == torch.strided else None
        number, before, cells_before = self._numbers.get(t, (None, None, None))
        # `t.data = other` gives it other cells, and no operation says so. Then it is a tensor that the recording does not explain
        if number is None or not made and (now, cells) != (before, cells_before):
            number, before = self._next, None
            self._next += 1
        self._numbers[t] = (number, now, cells)
        return f"%{number}" if now == before else f"%{number}:{now}"

    def _memory(self, t: torch.Tensor) -> int:
        """The same number for tensors on the same memory. It never comes back for another memory."""
        storage = t.untyped_storage()
        if storage._cdata not in self._memories:
            if len(self._memories) >= self._full:
                self._memories = {k: m for k, m in self._memories.items() if not m[0].expired()}
                self._full = max(1000, 2 * len(self._memories))
            # while this weak reference is there, the address is not used again
            self._memories[storage._cdata] = (StorageWeakRef(storage), self._next_memory)
            self._next_memory += 1
        return self._memories[storage._cdata][1]
