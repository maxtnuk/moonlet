"""Write down what a PyTorch program does, one log for each rank, for `moonlet follow` to compare with a system file.

    from moonlet.torch import Log

    with Log("logs") as log:
        log.input("x", x)                       # x of the system
        log.input("w", w, start=[2 * rank, 0])  # this piece begins at this cell of the whole w
        y = x @ w
        dist.all_reduce(y)
        log.result(y)

Then `moonlet follow system.moonlet logs` says whether every rank did what the system says.

The cells of inputs and weights are not written, only names, shapes, element types and which tensor is which. Numbers in the program are:
the 0.5 of `x * 0.5` and of `torch.tensor(0.5)`, and also a number that the program reads from a tensor, with `item()` or in
`torch.tensor([t])`. `Log("logs", cells=True)` also writes the inputs as NumPy files, and `moonlet follow … --inputs <folder>` compares them with the files of the whole inputs. A line is written at once, so a rank that hangs has a
log too. What is not seen: other threads, what a compiled function does inside, and other libraries that write to the memory of a tensor. After
`numpy()` nothing is assumed about its cells any more, but only if that was called on it while the log was open.

This module needs PyTorch, which the rest of the package does not. A log has one line for each thing that happens:

    aten::mm(self=%0, mat2=%1) -> %2:float32[6,8]&2 @ train.py:12
    begin 0 c10d::allreduce_(tensors=[%2], …) group 0 [0,1] reduce sum @ train.py:13
    began 0 -> …
    waited 0

`%2` is a tensor, with its element type, shape and memory where these are new; `!%2` is written to.
"""

import ctypes
import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TextIO

try:
    import torch
    import torch.distributed as dist
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
    from torch.utils.weak import WeakIdKeyDictionary
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("moonlet.torch needs PyTorch: pip install torch", name=e.name) from e

__all__ = ["Log"]

FIRST, LAST = (2, 14), (2, 16)
"""The versions that this was tested with. It uses parts of PyTorch that are not public, so another version can log something wrong."""

_COLLECTIVES = ("c10d", "_c10d_functional", "_c10d_functional_autograd")
_NO_COLLECTIVES = ("wait_tensor", "wait_tensors", "_wrap_tensor_autograd")
_REDUCTIONS = ("sum", "avg", "product", "min", "max", "band", "bor", "bxor", "premul_sum")
_ASKS = ("is_completed", "is_success", "get_future", "get_future_result", "result", "synchronize", "block_current_stream", "exception")
_SHARES = ("numpy", "__array__", "__dlpack__", "data_ptr")
_HERE, _TORCH, _PYTHON = os.path.abspath(__file__), os.path.dirname(torch.__file__), os.path.dirname(os.__file__)


def _check_version(version: str) -> None:
    numbers = tuple(int(n) for n in version.split(".")[:2])
    if not FIRST <= numbers <= LAST:
        first, last = (".".join(map(str, v)) for v in (FIRST, LAST))
        raise ImportError(
            f"moonlet.torch works with PyTorch {first} to {last}, and this is {version}. It needs TorchDispatchMode, the operations c10d and "
            "_c10d_functional, Work.unbox, ProcessGroup.unbox and the method op of the script class ReduceOp as they are there"
        )


_check_version(torch.__version__)


def _save(path: Path, t: torch.Tensor) -> None:
    """As a file of NumPy, which may not be installed, and does not know bfloat16."""
    if t.dtype == torch.bfloat16:
        t = t.float()
    kinds = {torch.float64: "<f8", torch.float32: "<f4", torch.float16: "<f2", torch.int64: "<i8", torch.int32: "<i4"}
    if t.dtype not in kinds:
        raise TypeError(f"the cells of a tensor of the type {t.dtype} cannot be written")
    # the comma makes a tuple of one size
    head = f"{{'descr': '{kinds[t.dtype]}', 'fortran_order': False, 'shape': ({''.join(f'{n}, ' for n in t.shape)}), }}".encode()
    head += b" " * (63 - (10 + len(head)) % 64) + b"\n"
    cells = ctypes.string_at(torch._C.TensorBase.data_ptr(t), t.nbytes) if t.numel() else b""
    path.write_bytes(b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head + cells)


class Log(TorchDispatchMode):
    """Writes the log of this rank to a folder, which all ranks can share. The process group must be there, if there is one."""

    _open: Log | None = None

    def __init__(self, folder: str | os.PathLike[str], cells: bool = False) -> None:
        super().__init__()
        self._path = Path(folder)
        self._cells = cells
        self._rank = 0
        self._file: TextIO | None = None
        # weak, so that nothing lives longer because of the log. A tensor that is made later never gets the number of one that is gone
        self._numbers = WeakIdKeyDictionary()
        self._next = 0
        self._memories: dict[int, tuple[StorageWeakRef, int]] = {}
        self._next_memory = 0
        self._works: dict[int, Any] = {}
        self._asked: set[int] = set()
        self._begun = 0
        self._full = 1000
        self._patched: list[tuple[type, str, Any]] = []

    def input(self, name: str, tensor: torch.Tensor, start: Sequence[int] | None = None, axes: Sequence[str] | None = None) -> None:
        """Say that `tensor` is the input `name` of the system, or the piece of it that begins at the cell `start`.

        `axes` are the names of its axes, if they are not in the order of the system; `start` is in the order of `tensor`.

        Without `start`, `moonlet follow` takes it for the piece that the system gives this rank, and says that this is a condition of its
        answer. Without `axes` too, it finds the axes by their sizes, and asks for `axes` if two have the same.
        """
        at = "" if start is None else f" at [{','.join(str(int(s)) for s in start)}]"
        self._write(f"input {name} {self._tensor(tensor)}{at}{'' if axes is None else ' axes ' + ','.join(axes)}")
        if self._cells:
            with _disable_current_modes():
                _save(self._path / f"rank{self._rank}.{name}.npy", tensor.detach().resolve_neg().cpu().contiguous())

    def result(self, tensor: torch.Tensor) -> None:
        """Say that `tensor` is what the system returns, or the piece of it that this rank has.

        If the system returns several values, call this once for each, in its order.
        """
        self._write(f"result {self._tensor(tensor)} @ {self._place()}")

    def __enter__(self) -> Self:
        if Log._open is not None:
            raise RuntimeError("another log is open in this process")
        rank, ranks = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        self._rank = rank
        self._path.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path / f"rank{rank}.log", "w", encoding="utf-8")
        self._write(f"moonlet log 1\ntorch {torch.__version__}\nrank {rank} of {ranks}")
        Log._open = self
        self._patch()
        return super().__enter__()

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        super().__exit__(kind, error, trace)
        for of, name, own in self._patched:
            if own is None:
                delattr(of, name)
            else:
                setattr(of, name, own)
        self._patched.clear()
        Log._open = None
        text = " ".join(f"{kind.__name__}: {error}".split())[:200] if kind else ""
        self._write(f"stopped {text}" if kind else "finished")
        assert self._file is not None
        self._file.close()
        self._file = None

    def _write(self, line: str) -> None:
        if self._file is None:
            raise RuntimeError("the log is not open: use it as `with Log(folder) as log`")
        self._file.write(line + "\n")
        self._file.flush()

    # these are methods for which no operation is dispatched

    def _replace(self, of: type, name: str, make: Any) -> None:
        self._patched.append((of, name, vars(of).get(name)))
        setattr(of, name, make(name, getattr(of, name)))

    def _patch(self) -> None:
        def waits(_: str, method: Any) -> Any:
            def wait(work: Any, *args: Any, **kwargs: Any) -> Any:
                done = method(work, *args, **kwargs)
                number = self._number_of(work)
                if number is not None:
                    self._write(f"waited {number}")
                    # nothing that comes later is about this work, and it holds the tensors
                    del self._works[number]
                return done

            return wait

        def asks(name: str, method: Any) -> Any:
            def ask(work: Any, *args: Any, **kwargs: Any) -> Any:
                number = self._number_of(work)
                # once is enough: a program can ask in a loop
                if number is not None and number not in self._asked:
                    self._asked.add(number)
                    self._write(f"asked {number} {name}")
                return method(work, *args, **kwargs)

            return ask

        def shares(name: str, method: Any) -> Any:
            def share(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                self._write(f"torch::{name}(self=!{self._tensor(tensor)}) -> none @ {self._place()}")
                return method(tensor, *args, **kwargs)

            return share

        self._replace(dist.Work, "wait", waits)
        for name in _ASKS:
            self._replace(dist.Work, name, asks)
        for name in _SHARES:
            self._replace(torch.Tensor, name, shares)

    def _number_of(self, work: Any) -> int | None:
        return next((n for n, w in self._works.items() if w is work), None)

    # what is written

    def _tensor(self, t: torch.Tensor, made: bool = False) -> str:
        """`made`: by the operation that is written, which can also give a tensor another shape."""
        now = f"{str(t.dtype).removeprefix('torch.')}[{','.join(map(str, t.shape))}]&{self._memory(t)}"
        cells = (t.storage_offset(), t.stride()) if t.layout == torch.strided else None
        number, before, cells_before = self._numbers.get(t, (None, None, None))
        # `t.data = other` gives it other cells, and no operation says so. Then it is a tensor that the log does not explain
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

    def _value(self, a: Any, written: bool = False, made: bool = False) -> str:
        if isinstance(a, torch.Tensor):
            return ("!" if written else "") + self._tensor(a, made)
        if isinstance(a, (list, tuple)):
            return f"[{', '.join(self._value(x, written, made) for x in a)}]"
        if a is None or isinstance(a, bool):
            return str(a).lower()
        if isinstance(a, (int, float)):
            return repr(a)
        if isinstance(a, str):
            return "'" + a.replace("'", "").replace("\n", " ") + "'"
        name = a._type().name() if isinstance(a, torch.ScriptObject) else type(a).__name__
        return "?" + "".join(c if c.isalnum() else "_" for c in name or "object")

    @staticmethod
    def _number(t: Any) -> str:
        """The number of a tensor with one cell that was made of numbers, as one more argument. On another device it would have to wait."""
        kinds = (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32)
        if type(t) is not torch.Tensor or t.numel() != 1 or t.device.type != "cpu" or t.dtype not in kinds:
            return ""
        with _disable_current_modes():
            return f", value={t.item()!r}"

    @staticmethod
    def _arguments(func: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> Iterable[tuple[Any, Any]]:
        """All of them: PyTorch leaves out those that have their default, also `async_op=True`."""
        for k, a in enumerate(func._schema.arguments):
            if k < len(args) and not a.kwarg_only:
                yield a, args[k]
            elif a.name in kwargs:
                yield a, kwargs[a.name]
            elif a.has_default_value():
                yield a, a.default_value

    @staticmethod
    def _place() -> str:
        def own(file: str) -> bool:
            library = file.startswith((_TORCH, "<")) or file.startswith(_PYTHON) and "site-packages" not in file
            return not library and os.path.abspath(file) != _HERE

        f = sys._getframe(1)
        while f is not None and not own(f.f_code.co_filename):
            f = f.f_back
        return f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}" if f else "?"

    @staticmethod
    def _group(args: Sequence[Any]) -> str:
        """The name that all ranks have for a group, and its ranks in their order."""
        world = dist.distributed_c10d._world
        groups = [dist.ProcessGroup.unbox(a) for a in args if isinstance(a, torch.ScriptObject) and a._type().name() == "ProcessGroup"]
        named = [g for a in args if isinstance(a, str) for g, name in world.pg_names.items() if name == a]
        # the last one: the text for the reduction comes before the name of the group
        group = (groups + named)[-1]
        ranks = world.pg_group_ranks[group]
        return f"group {world.pg_names[group].replace(' ', '_')} [{','.join(map(str, sorted(ranks, key=ranks.get)))}]"

    @staticmethod
    def _reduction(given: dict[str, Any]) -> str:
        op = given.get("reduce_op")
        if isinstance(op, torch.ScriptObject):
            number = int(op.op())
            op = _REDUCTIONS[number] if number < len(_REDUCTIONS) else None
        return f" reduce {op.lower()}" if isinstance(op, str) else ""

    def __torch_dispatch__(self, func: Any, types: Any, args: Sequence[Any] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        if not isinstance(func, torch._ops.OpOverload):
            self._write(f"torch::{func.name()}() -> none @ {self._place()}")
            return func(*args, **kwargs)
        if torch.is_inference_mode_enabled() and func.has_kernel_for_dispatch_key(torch._C.DispatchKey.CompositeImplicitAutograd):
            # here such an operation arrives as one, and otherwise as those of which it consists
            super().__enter__()
            try:
                return func.decompose(*args, **kwargs)
            finally:
                super().__exit__(None, None, None)
        name = func._schema.name
        given = [(a, v) for a, v in self._arguments(func, args, kwargs) if a.name not in ("device", "pin_memory", "layout")]
        text = ", ".join(f"{a.name}={self._value(v, a.alias_info is not None and a.alias_info.is_write)}" for a, v in given)
        if name == "aten::lift_fresh":
            text += self._number(args[0])
        text, place = f"{name}({text})", self._place()
        if func.namespace not in _COLLECTIVES or name.split("::")[1] in _NO_COLLECTIVES:
            out = func(*args, **kwargs)
            self._write(f"{text} -> {self._value(out, made=True)} @ {place}")
            return out
        number, self._begun = self._begun, self._begun + 1
        self._write(f"begin {number} {text} {self._group(args)}{self._reduction({a.name: v for a, v in given})} @ {place}")
        out = func(*args, **kwargs)
        for work in out if isinstance(out, (list, tuple)) else [out]:
            if isinstance(work, torch.ScriptObject) and work._type().name() == "Work":
                self._works[number] = dist.Work.unbox(work)
        self._write(f"began {number} -> {self._value(out, made=True)}")
        return out
