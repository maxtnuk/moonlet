"""What a module or a function says about its inputs by itself: the names of its weights and arguments."""

from __future__ import annotations

import ctypes
import inspect
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils import _pytree as pytree
from torch.utils.weak import WeakIdKeyDictionary

from moonlet._recorded_names import Name, Table, plain

from . import _shards as shards

KINDS = {
    torch.float64: "<f8",
    torch.float32: "<f4",
    torch.bfloat16: "<f4",
    torch.float16: "<f2",
    torch.int64: "<i8",
    torch.int32: "<i4",
    torch.bool: "<i4",
}


def save(path: Path, t: torch.Tensor) -> None:
    """As a file of NumPy, which may not be installed, and does not know bfloat16."""
    kind = KINDS[t.dtype]
    if t.dtype == torch.bfloat16:
        t = t.float()
    # a plan has no bool, and its masks are the whole numbers 0 and 1
    if t.dtype == torch.bool:
        t = t.int()
    # the comma makes a tuple of one size
    head = f"{{'descr': '{kind}', 'fortran_order': False, 'shape': ({''.join(f'{n}, ' for n in t.shape)}), }}".encode()
    head += b" " * (63 - (10 + len(head)) % 64) + b"\n"
    # with `torch.set_default_device` this would call the method of `torch.Tensor`, which a recording has as the program's
    with torch._C.DisableTorchFunction():
        cells = ctypes.string_at(torch._C.TensorBase.data_ptr(t), t.nbytes) if t.numel() else b""
    path.write_bytes(b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head + cells)


def parts(value: Any) -> Iterable[tuple[list[str], Any]]:
    """What is in lists, tuples, dictionaries and the like, with the way there."""
    for path, part in pytree.tree_flatten_with_path(value)[0]:
        yield [str(getattr(k, "idx", getattr(k, "key", getattr(k, "name", k)))) for k in path], part


class Inputs:
    """The weights and arguments that nothing has read yet, with their names in the plan."""

    def __init__(self, model: torch.nn.Module | None, names: Mapping[str, str]) -> None:
        self._model = model
        self._names = Table(names)
        self._unread = WeakIdKeyDictionary()
        self._places = WeakIdKeyDictionary()
        self._said = WeakIdKeyDictionary()

    def take(self, t: torch.Tensor) -> list[Name]:
        """The names of a tensor that is read for the first time."""
        return self._unread.pop(t, []) if self._unread else []

    def say(self, t: torch.Tensor, name: str) -> None:
        """The program names it itself, so what it is as a weight or an argument does not count."""
        self.take(t)
        self._said.setdefault(t, set()).add(name)

    def place(self, t: torch.Tensor) -> shards.Place | str | None:
        """Where the piece is that `t` is of a `DTensor`, or why that cannot be said. `None` for any other tensor."""
        return self._places.get(t)

    def _add(self, t: torch.Tensor, names: list[Name]) -> None:
        """Operations read the piece of a `DTensor`, and not the `DTensor`."""
        piece = shards.mine(t)
        if piece is not t:
            self._places[piece] = shards.place(t)
        self._unread[piece] = list(dict.fromkeys([*self._unread.get(piece, []), *names]))

    def clear(self) -> None:
        self._unread.clear()
        self._places.clear()
        self._said.clear()

    def weights(self) -> None:
        """The weights of the model, and its buffers. Of one with several names, the one in the table counts, or else the first."""
        if self._model is None:
            return
        all_ = WeakIdKeyDictionary()
        for name, t in [*self._model.named_parameters(remove_duplicate=False), *self._model.named_buffers(remove_duplicate=False)]:
            all_.setdefault(t, []).append(name)
        whose: dict[str, str] = {}
        for t, own in all_.items():
            said = {to: n for n in own if (to := self._names.of(n))}
            for to, n in said.items():
                if to.name in whose:
                    raise ValueError(f"`names`: `{whose[to.name]}` and `{n}` are both `{to.name}`, and they are two tensors")
                whose[to.name] = n
            self._add(t, list(said) or [Name(plain(own[0]))])

    def arguments(self, f: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
        given = list(self._arguments_of(f, args, kwargs))
        self._check([name for name, _ in given], inspect.signature(f).parameters)
        for name, t in given:
            own = self._names.of(name) or Name(name)
            # a second line would take back what the program said about its cells
            if isinstance(t, torch.Tensor) and own.name not in self._said.get(shards.mine(t), ()):
                self._add(t, [own])

    @staticmethod
    def _arguments_of(f: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Iterable[tuple[str, Any]]:
        """The names that a function has for what it is given: `x`, `args.0`, and `batch.ids` for the entry of a dictionary."""
        bound = inspect.signature(f).bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            many = bound.signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD
            for path, part in parts(value):
                yield plain(".".join(path if many else [name, *path])), part

    def _check(self, given: Sequence[str], parameters: Iterable[str]) -> None:
        """A row for nothing is a mistake in writing, or about an argument that has its default."""
        weights = []
        if self._model is not None:
            both = (self._model.named_parameters(remove_duplicate=False), self._model.named_buffers(remove_duplicate=False))
            weights = [name for part in both for name, _ in part]
        if wrong := self._names.without([*weights, *given, *parameters]):
            known = ", ".join(f"`{n}`" for n in [*given, *weights[:10]]) + (f" and {len(weights) - 10} more" if len(weights) > 10 else "")
            raise ValueError(f"`names`: `{wrong[0]}` is no weight, buffer or argument. There are {known}")
