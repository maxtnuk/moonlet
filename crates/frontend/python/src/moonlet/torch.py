"""Write down what a PyTorch program does, one log for each rank, for `moonlet follow` to compare with a system file.

    from moonlet.torch import Log

    with Log("logs") as log:
        log.input("x", x)                       # x of the system
        log.input("w", w, start=[2 * rank, 0])  # this piece begins at this cell of the whole w
        y = x @ w
        dist.all_reduce(y)
        log.result(y)

A module says the same by itself: its weights and buffers have names, `forward` has names for its arguments, and what it returns is the
result. A function does this with `log.call`. `names` is for those that the system calls something else:

    with Log("logs", model, names={"layers.{layer}.mlp.up_proj.weight": "layers_mlp_up"}):
        y = model(x)

    with Log("logs") as log:
        y = log.call(f, x, w)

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
import inspect
import os
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TextIO

try:
    import torch
    import torch.distributed as dist
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils import _pytree as pytree
    from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
    from torch.utils.weak import WeakIdKeyDictionary
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("moonlet.torch needs PyTorch: pip install torch", name=e.name) from e

from moonlet._log_names import Name, Table, plain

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


_KINDS = {torch.float64: "<f8", torch.float32: "<f4", torch.bfloat16: "<f4", torch.float16: "<f2", torch.int64: "<i8", torch.int32: "<i4"}


def _save(path: Path, t: torch.Tensor) -> None:
    """As a file of NumPy, which may not be installed, and does not know bfloat16."""
    kind = _KINDS[t.dtype]
    if t.dtype == torch.bfloat16:
        t = t.float()
    # the comma makes a tuple of one size
    head = f"{{'descr': '{kind}', 'fortran_order': False, 'shape': ({''.join(f'{n}, ' for n in t.shape)}), }}".encode()
    head += b" " * (63 - (10 + len(head)) % 64) + b"\n"
    cells = ctypes.string_at(torch._C.TensorBase.data_ptr(t), t.nbytes) if t.numel() else b""
    path.write_bytes(b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head + cells)


def _parts(value: Any) -> Iterable[tuple[list[str], Any]]:
    """What is in lists, tuples, dictionaries and the like, with the way there."""
    for path, part in pytree.tree_flatten_with_path(value)[0]:
        yield [str(getattr(k, "idx", getattr(k, "key", getattr(k, "name", k)))) for k in path], part


def _arguments_of(f: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Iterable[tuple[str, Any]]:
    """The names that a function has for what it is given: `x`, `args.0`, and `batch.ids` for the entry of a dictionary."""
    bound = inspect.signature(f).bind(*args, **kwargs)
    for name, value in bound.arguments.items():
        many = bound.signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD
        for path, part in _parts(value):
            yield plain(".".join(path if many else [name, *path])), part


class Log(TorchDispatchMode):
    """Writes the log of this rank to a folder, which all ranks can share. The process group must be there, if there is one.

    With a `model`, its weights, its buffers and the arguments of its `forward` are the inputs, and what it returns is the result. Only what
    the run reads is in the log. `names` says how the system calls them, such as `{"up_proj.weight": "up"}`, or `"up[ffn, hidden]"` with the
    axes of the tensor, which are needed if two of them have the same size. `{layer}` is any number: `"layers.{layer}.up.weight": "layers_up"`
    is `layers_up@0` for layer 0, as in the system. Of a weight with several names, the one in `names` counts, or else the first.

    One log is one call. The log changes nothing that the model computes or sends, and takes its hooks away at the end.
    """

    _open: Log | None = None

    def __init__(
        self,
        folder: str | os.PathLike[str],
        model: torch.nn.Module | None = None,
        *,
        names: Mapping[str, str] | None = None,
        cells: bool = False,
    ) -> None:
        super().__init__()
        if model is not None and not isinstance(model, torch.nn.Module):
            raise TypeError(f"the model must be a torch.nn.Module, and this is a {type(model).__name__}. `log.call(f, …)` is for functions")
        self._model = model
        self._names = Table(names or {})
        # the weights and arguments that nothing has read yet, with their names
        self._unread = WeakIdKeyDictionary()
        self._hooks: list[Any] = []
        self._depth = 0
        self._called = False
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
        self._unread.pop(tensor, None)
        at = "" if start is None else f" at [{','.join(str(int(s)) for s in start)}]"
        self._write(f"input {name} {self._tensor(tensor)}{at}{'' if axes is None else ' axes ' + ','.join(axes)}")
        if self._cells and not self._save_cells(name, tensor):
            raise TypeError(f"the cells of {name} of the type {tensor.dtype} cannot be written")

    def _save_cells(self, name: str, tensor: torch.Tensor) -> bool:
        """`False` if NumPy has no such type. `moonlet follow` says then that they are not there."""
        if tensor.dtype not in _KINDS:
            return False
        with _disable_current_modes():
            _save(self._path / f"rank{self._rank}.{name}.npy", tensor.detach().resolve_neg().cpu().contiguous())
        return True

    def result(self, tensor: torch.Tensor) -> None:
        """Say that `tensor` is what the system returns, or the piece of it that this rank has.

        If the system returns several values, call this once for each, in its order.
        """
        self._write(f"result {self._tensor(tensor)} @ {self._place()}")

    def call[**P, T](self, f: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        """`f(…)`, and say that its arguments are the inputs and what it returns is the result."""
        if isinstance(f, torch.nn.Module):
            if f is not self._model:
                raise TypeError("Log(folder, model) is for modules: it also knows the names of the weights")
            return f(*args, **kwargs)
        self._begin(f, args, kwargs)
        try:
            out = f(*args, **kwargs)
        finally:
            self._depth -= 1
        if self._depth == 0:
            self._results(out)
        return out

    # what a module or a function says by itself

    def _weights(self, model: torch.nn.Module) -> None:
        all_ = WeakIdKeyDictionary()
        for name, t in [*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)]:
            all_.setdefault(t, []).append(name)
        whose: dict[str, str] = {}
        for t, own in all_.items():
            said = {to: n for n in own if (to := self._names.of(n))}
            for to, n in said.items():
                if to.name in whose:
                    raise ValueError(f"names: {whose[to.name]} and {n} are both {to.name}, and they are two tensors")
                whose[to.name] = n
            self._unread[t] = list(said) or [Name(plain(own[0]))]

    def _begin(self, f: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
        """The outermost call begins."""
        if self._depth == 0:
            if self._called:
                raise RuntimeError(
                    "a log is about one call, and this is the second one. Open another Log, with another folder, for each call"
                )
            given = list(_arguments_of(f, args, kwargs))
            self._check_names([name for name, _ in given], inspect.signature(f).parameters)
            self._called = True
            for name, t in given:
                if isinstance(t, torch.Tensor):
                    self._unread[t] = list(dict.fromkeys([*self._unread.get(t, []), self._names.of(name) or Name(name)]))
        self._depth += 1

    def _check_names(self, given: Sequence[str], parameters: Iterable[str]) -> None:
        """A row for nothing is a mistake in writing, or about an argument that has its default."""
        weights = []
        if self._model is not None:
            parts = (self._model.named_parameters(remove_duplicate=False), self._model.named_buffers(remove_duplicate=False))
            weights = [name for part in parts for name, _ in part]
        if wrong := self._names.without([*weights, *given, *parameters]):
            known = ", ".join([*given, *weights[:10]]) + (f" and {len(weights) - 10} more" if len(weights) > 10 else "")
            raise ValueError(f"names: {wrong[0]!r} is no weight, buffer or argument. There are {known}")

    def _results(self, out: Any) -> None:
        for _, part in _parts(out):
            if isinstance(part, torch.Tensor):
                self.result(part)
            elif part is not None and not isinstance(part, (bool, int, float, complex, str)):
                kind = type(part).__name__
                warnings.warn(f"the log does not have the tensors of a {kind} that was returned. Say them with log.result(…)", stacklevel=2)

    def __enter__(self) -> Self:
        if Log._open is not None:
            raise RuntimeError("another log is open in this process")
        if self._model is not None:
            self._weights(self._model)
        rank, ranks = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        self._rank = rank
        self._path.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path / f"rank{rank}.log", "w", encoding="utf-8")
        self._write(f"moonlet log 1\ntorch {torch.__version__}\nrank {rank} of {ranks}")
        Log._open = self
        self._patch()
        if self._model is not None:

            def before(model: torch.nn.Module, args: Any, kwargs: dict[str, Any]) -> None:
                self._begin(model.forward, args, kwargs)

            def after(_model: Any, _args: Any, _kwargs: Any, out: Any) -> None:
                # it is also called if `before` refused the call
                last, self._depth = self._depth == 1, max(0, self._depth - 1)
                if last:
                    self._results(out)

            # they come last, so they see what the other hooks made
            self._hooks = [
                self._model.register_forward_pre_hook(before, with_kwargs=True),
                self._model.register_forward_hook(after, with_kwargs=True, always_call=True),
            ]
        return super().__enter__()

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        super().__exit__(kind, error, trace)
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._unread.clear()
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
        for name, axes in self._unread.pop(t, ()) if self._unread else ():
            # its line comes before the one that reads it, so the cells are those that are read
            self._write(f"input {name} {self._tensor(t)}{'' if axes is None else ' axes ' + ','.join(axes)}")
            if self._cells:
                self._save_cells(name, t)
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
