"""Records one rank."""

from __future__ import annotations

import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import FrameType, MappingProxyType, ModuleType, TracebackType
from typing import Any, Self, TextIO

import torch
import torch.distributed as dist
from torch.distributed.tensor._sharding_prop import ShardingPropagator
from torch.nn.modules.module import register_module_forward_hook, register_module_forward_pre_hook
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from moonlet._recorded_names import dimension

from . import _shards as shards
from ._inputs import KINDS, Inputs, parts, save
from ._ops import Ops, Stated
from ._tensors import Tensors

_COLLECTIVES = ("c10d", "_c10d_functional", "_c10d_functional_autograd")
_NO_COLLECTIVES = ("wait_tensor", "wait_tensors", "_wrap_tensor_autograd")
_REDUCTIONS = ("sum", "avg", "product", "min", "max", "band", "bor", "bxor", "premul_sum")
_ASKS = ("is_completed", "is_success", "get_future", "get_future_result", "result", "synchronize", "block_current_stream", "exception")
_SHARES = ("numpy", "__array__", "__dlpack__", "data_ptr")
_HERE, _TORCH, _PYTHON = os.path.dirname(os.path.abspath(__file__)), os.path.dirname(torch.__file__), os.path.dirname(os.__file__)


class Recorder(TorchDispatchMode):
    """Writes what this rank does to a file in a folder, which all ranks can share. The process group must be there, if there is one.

    With a `model`, its weights, its buffers and the arguments of its `forward` are the inputs, and what it returns is the result. Only what
    the run reads is in the recording. `names` says how the plan calls them:

        {"up_proj.weight": "up"}
        {"up_proj.weight": "up[ffn, hidden]"}      # with the axes: needed if two have the same size
        {"q_proj.weight": "q[heads·hd, hidden]"}   # or if two are one dimension
        {"layers.{layer}.up.weight": "layers_up"}  # any number: `layers_up@0` for layer 0, as in the plan

    Of a weight with several names, the one in `names` counts, or else the first.

    `ops` are functions that stand for one instruction of the plan, whose inside is not compared: `{"delta_rule": chunk_gated_delta_rule}`
    for a model with `op delta_rule query{*, tok, kd}, … -> {*, tok, vd}`. Its operands have the names of the arguments. If the sizes do not
    say which axes the result has, it is `(chunk_gated_delta_rule, "[1, tok, heads·per, vd]")`. The answer is then `matches, if …`.

    One recording is one call. The `Recorder` changes nothing that the model computes or sends, and takes its hooks away at the end.
    """

    _open: Recorder | None = None

    def __init__(
        self,
        folder: str | os.PathLike[str],
        model: torch.nn.Module | None = None,
        *,
        names: Mapping[str, str] | None = None,
        cells: bool = False,
        ops: Mapping[str, Stated] | None = None,
    ) -> None:
        super().__init__()
        if model is not None and not isinstance(model, torch.nn.Module):
            raise TypeError(
                f"the model must be a `torch.nn.Module`, and this is a `{type(model).__name__}`. `rec.call(f, …)` is for functions"
            )
        self._model = model
        self._inputs = Inputs(model, names or {})
        self._ops = Ops(ops or {})
        self._tensors = Tensors()
        self._hooks: list[Any] = []
        self._with_kwargs: int | None = None
        self._depth = 0
        self._called = False
        self._path = Path(folder)
        self._cells = cells
        self._rank = 0
        self._file: TextIO | None = None
        self._works: dict[int, Any] = {}
        self._asked: set[int] = set()
        self._gpus: dict[int, int] = {}
        self._begun = 0
        self._together: dict[Any, int] = {}
        self._made_of: Any = None
        self._in_library = False
        self._patched: list[tuple[type | ModuleType, str, Any]] = []

    def __fspath__(self) -> str:
        """The folder, so that `Plan.follow` can have the `Recorder`."""
        if self._file is not None:
            raise RuntimeError("the `Recorder` is still open. Compare after the `with` statement, when all ranks have closed theirs")
        return os.fspath(self._path)

    def input(
        self,
        name: str,
        tensor: torch.Tensor,
        start: Sequence[int] | None = None,
        axes: Sequence[str] | None = None,
        *,
        whole: Sequence[int] | None = None,
    ) -> None:
        """Say that `tensor` is the input `name` of the plan, or the piece of it that begins at the cell `start`.

        `axes` are the names of its axes, if they are not in the order of the plan, and `"heads·hd"` for two in one dimension; `start` is in
        the order of `tensor`.

        `whole` is the shape of the undivided input, in the order of `tensor`: without it, nobody who has only the recording can tell a piece from
        the whole. It needs `start`, and `axes` if two axes have the same size.

        Without `start`, `Plan.follow` takes it for the piece that the plan gives this rank, and says that this is a condition of its
        answer. Without `axes` too, it finds the axes by their sizes, and asks for `axes` if two have the same.

        Of a `DTensor`, this is about the piece of this rank. The `DTensor` says itself where that begins, and its axes are found by their sizes.
        """
        place = None if start is None else shards.Place(list(start), [])
        if whole is not None:
            place = shards.said(name, list(shards.mine(tensor).shape), start, whole)
        if place is None and isinstance(tensor, shards.DTensor):
            own = shards.place(tensor)
            if isinstance(own, str):
                raise ValueError(f"the piece that this rank has of `{name}` cannot be said: {own}")
            place = own
        axes = None if axes is None else [dimension(a) for a in axes]
        tensor = shards.mine(tensor)
        self._inputs.say(tensor, name)
        self._write_input(name, tensor, place, axes)
        if self._cells and not self._save_cells(name, tensor):
            raise TypeError(f"the cells of `{name}` of the type `{tensor.dtype}` cannot be written")

    def _write_input(self, name: str, tensor: torch.Tensor, place: shards.Place | None, axes: Sequence[str] | None) -> None:
        def cells(of: Sequence[int]) -> str:
            return f"[{','.join(str(int(n)) for n in of)}]"

        at = "" if place is None else f" at {cells(place.start)}" + (f" of {cells(place.whole)}" if place.whole else "")
        self._write(f"input {name} {self._tensors.text(tensor)}{at}{'' if axes is None else ' axes ' + ','.join(axes)}")

    def _save_cells(self, name: str, tensor: torch.Tensor) -> bool:
        """`False` if NumPy has no such type. `Plan.follow` says then that they are not there."""
        if tensor.dtype not in KINDS:
            return False
        with _disable_current_modes():
            save(self._path / f"rank{self._rank}.{name}.npy", tensor.detach().resolve_neg().cpu().contiguous())
        return True

    def result(self, tensor: torch.Tensor) -> None:
        """Say that `tensor` is what the plan returns, or the piece of it that this rank has.

        If the plan returns several values, call this once for each, in its order.
        """
        self._write(f"result {self._tensor(tensor)} @ {self._place()}")

    def call[**P, T](self, f: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        """`f(…)`, and say that its arguments are the inputs and what it returns is the result."""
        if isinstance(f, torch.nn.Module):
            if f is not self._model:
                raise TypeError("`Recorder(folder, model)` is for modules: it also knows the names of the weights")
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

    def _begin(self, f: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
        """Only the outermost call says what the inputs are."""
        if self._depth == 0:
            if self._called:
                raise RuntimeError(
                    "a recording is of one call, and this is the second one. Open another `Recorder`, with another folder, for each call"
                )
            self._inputs.arguments(f, args, kwargs)
            self._called = True
        self._depth += 1

    def _results(self, out: Any) -> None:
        for _, part in parts(out):
            if isinstance(part, torch.Tensor):
                self.result(part)
            elif part is not None and not isinstance(part, (bool, int, float, complex, str)):
                kind = type(part).__name__
                warnings.warn(
                    f"the recording does not have the tensors of a `{kind}` that was returned. Say them with `rec.result(…)`", stacklevel=2
                )

    def __enter__(self) -> Self:
        if Recorder._open is not None:
            raise RuntimeError("another `Recorder` is open in this process")
        self._inputs.weights()
        rank, ranks = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        self._rank = rank
        self._tensors.without_cells = torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE)
        self._cells = self._cells and self._tensors.without_cells is None
        self._path.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path / f"rank{rank}.rec", "w", encoding="utf-8")
        self._write(f"moonlet recording 1\ntorch {torch.__version__}\nrank {rank} of {ranks}")
        self._ops.begin(self._write, self._value, self._place)
        Recorder._open = self
        self._patch()
        if self._model is not None:
            self._hooks = [*self._watch_model(self._model), *self._say_modules(self._model)]
        return super().__enter__()

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        super().__exit__(kind, error, trace)
        self._ops.end()
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        if self._model is not None:
            self._model._forward_pre_hooks_with_kwargs.pop(self._with_kwargs, None)
        self._inputs.clear()
        for of, name, own in self._patched:
            if own is None:
                delattr(of, name)
            else:
                setattr(of, name, own)
        self._patched.clear()
        Recorder._open = None
        text = " ".join(f"{kind.__name__}: {error}".split())[:200] if kind else ""
        self._write(f"stopped {text}" if kind else "finished")
        assert self._file is not None
        self._file.close()
        self._file = None

    def _watch_model(self, model: torch.nn.Module) -> list[Any]:
        """Write the inputs and results of the model."""

        def before(module: torch.nn.Module, args: Any, kwargs: Mapping[str, Any] = MappingProxyType({})) -> None:
            if module is model:
                self._begin(model.forward, args, kwargs)

        # without `kwargs` if the model raised and this is a hook for all modules
        def after(module: torch.nn.Module, *given: Any) -> None:
            if module is model:
                # it is also called if `before` refused the call
                last, self._depth = self._depth == 1, max(0, self._depth - 1)
                if last:
                    self._results(given[-1])

        if model._forward_hooks or model._forward_pre_hooks:
            # they come last, so they see what the other hooks made
            return [
                model.register_forward_pre_hook(before, with_kwargs=True),
                model.register_forward_hook(after, with_kwargs=True, always_call=True),
            ]
        # `TransformerEncoderLayer` computes in another way if it has hooks of its own
        first = register_module_forward_pre_hook(before)
        # a hook for all modules cannot ask for `kwargs`, but PyTorch looks here for each
        model._forward_pre_hooks_with_kwargs[first.id] = True
        self._with_kwargs = first.id
        return [first, register_module_forward_hook(after, with_kwargs=True, always_call=True)]

    def _say_modules(self, model: torch.nn.Module) -> list[Any]:
        """Write where each module within `model` begins and ends."""
        names = {id(m): name.replace("\n", " ") for name, m in model.named_modules() if name}
        thread = threading.get_ident()

        def says(word: str) -> Any:
            def say(module: torch.nn.Module, *_: Any) -> None:
                if id(module) in names and threading.get_ident() == thread:
                    self._write(f"{word} {names[id(module)]}")

            return say

        # for all modules, as in `_watch_model`
        return [register_module_forward_pre_hook(says("in")), register_module_forward_hook(says("out"), always_call=True)]

    def _write(self, line: str) -> None:
        if self._file is None:
            raise RuntimeError("the `Recorder` is not open: use it as `with Recorder(folder) as rec`")
        self._file.write(line + "\n")
        self._file.flush()

    # these are methods for which no operation is dispatched

    def _replace(self, of: type | ModuleType, name: str, make: Any) -> None:
        self._patched.append((of, name, vars(of).get(name)))
        setattr(of, name, make(name, getattr(of, name)))

    def _patch(self) -> None:
        def waits(_: str, method: Any) -> Any:
            def wait(work: Any, *args: Any, **kwargs: Any) -> Any:
                numbers = self._numbers_of(work)
                # gloo ends a `reduce_scatter_tensor` with operations of its own, which are no part of the program
                before, self._in_library = self._in_library, bool(numbers)
                try:
                    done = method(work, *args, **kwargs)
                finally:
                    self._in_library = before
                for number in numbers:
                    self._write(f"waited {number}")
                    # nothing that comes later is about this work, and it holds the tensors
                    del self._works[number]
                return done

            return wait

        def asks(name: str, method: Any) -> Any:
            def ask(work: Any, *args: Any, **kwargs: Any) -> Any:
                # once is enough: a program can ask in a loop
                for number in self._numbers_of(work):
                    if number not in self._asked:
                        self._asked.add(number)
                        self._write(f"asked {number} {name}")
                return method(work, *args, **kwargs)

            return ask

        def waits_for_gpu(_: str, method: Any) -> Any:
            def wait(device: Any = None) -> None:
                method(device)
                index = device if device is None or isinstance(device, int) else torch.device(device).index
                index = torch.cuda.current_device() if index is None else index
                for number in [n for n in self._works if self._gpus.get(n) == index]:
                    self._write(f"waited {number}")
                    del self._works[number]

            return wait

        def shares(name: str, method: Any) -> Any:
            def share(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                self._write(f"torch::{name}(self=!{self._tensor(tensor)}) -> none @ {self._place()}")
                return method(tensor, *args, **kwargs)

            return share

        def starts(_: str, method: Any) -> Any:
            def start(group: Any, *args: Any, **kwargs: Any) -> Any:
                self._together[group] = self._begun
                return method(group, *args, **kwargs)

            return start

        def ends(_: str, method: Any) -> Any:
            def end(group: Any, *args: Any, **kwargs: Any) -> Any:
                work = method(group, *args, **kwargs)
                first = self._together.pop(group, self._begun)
                if work is not None:
                    self._works.update({n: work for n in self._works if n >= first})
                return work

            return end

        def makes(_: str, method: Any) -> Any:
            def make(*args: Any, **kwargs: Any) -> Any:
                before, self._made_of = self._made_of, args[0] if args else kwargs.get("data")
                try:
                    return method(*args, **kwargs)
                finally:
                    self._made_of = before

            return make

        def hides(_: str, method: Any) -> Any:
            def hide(*args: Any, **kwargs: Any) -> Any:
                before, self._in_library = self._in_library, True
                try:
                    return method(*args, **kwargs)
                finally:
                    self._in_library = before

            return hide

        self._replace(torch, "tensor", makes)
        # it does each operation on a `DTensor` once more, to find out the shape of what comes out
        self._replace(ShardingPropagator, "_propagate_tensor_meta_non_cached", hides)
        works = [dist.Work, *([torch._C._distributed_c10d.FakeWork] if self._tensors.without_cells else [])]
        for work in works:
            self._replace(work, "wait", waits)
            for name in _ASKS:
                self._replace(work, name, asks)
        # NCCL gives one work for all messages of a `batch_isend_irecv`, and that of each message is never waited for
        self._replace(dist.ProcessGroup, "_start_coalescing", starts)
        self._replace(dist.ProcessGroup, "_end_coalescing", ends)
        self._replace(torch.cuda, "synchronize", waits_for_gpu)
        for name in _SHARES:
            self._replace(torch.Tensor, name, shares)

    def _numbers_of(self, work: Any) -> list[int]:
        return [n for n, w in self._works.items() if w is work]

    # what is written

    def _tensor(self, t: torch.Tensor, made: bool = False) -> str:
        t = shards.mine(t)
        for name, axes in self._inputs.take(t):
            place = self._inputs.place(t)
            if isinstance(place, str):
                warnings.warn(f"`{name}` is not an input in the recording: {place}", stacklevel=2)
                continue
            # its line comes before the one that reads it, so the cells are those that are read
            self._write_input(name, t, place, axes)
            if self._cells:
                self._save_cells(name, t)
        return self._tensors.text(t, made)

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

    def _number(self, t: Any) -> str:
        """The number of a tensor with one cell that was made of numbers, as one more argument."""
        kinds = (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32)
        if type(t) is not torch.Tensor or t.numel() != 1 or t.dtype not in kinds:
            return ""
        with _disable_current_modes():
            if t.device.type != "cpu":
                # to read it, the program would have to wait for the device
                data = self._made_of
                while isinstance(data, (list, tuple)) and len(data) == 1:
                    data = data[0]
                if type(data) not in (int, float):
                    return ""
                t = torch.tensor(data, dtype=t.dtype, device="cpu")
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
    def _place(f: FrameType | None = None) -> str:
        f = f or sys._getframe(1)
        while f is not None and not is_of_program(f.f_code.co_filename):
            f = f.f_back
        return f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}" if f else "?"

    @staticmethod
    def _group(args: Sequence[Any]) -> dist.ProcessGroup:
        world = dist.distributed_c10d._world
        groups = [dist.ProcessGroup.unbox(a) for a in args if isinstance(a, torch.ScriptObject) and a._type().name() == "ProcessGroup"]
        named = [g for a in args if isinstance(a, str) for g, name in world.pg_names.items() if name == a]
        # the last one: the text for the reduction comes before the name of the group
        return (groups + named)[-1]

    @staticmethod
    def _group_text(group: dist.ProcessGroup) -> str:
        """The name that all ranks have for a group, and its ranks in their order."""
        world = dist.distributed_c10d._world
        ranks = world.pg_group_ranks[group]
        return f"group {world.pg_names[group].replace(' ', '_')} [{','.join(map(str, sorted(ranks, key=ranks.get)))}]"

    @staticmethod
    def _reduction(given: dict[str, Any]) -> str:
        op = given.get("reduce_op")
        if isinstance(op, torch.ScriptObject):
            number = int(op.op())
            op = _REDUCTIONS[number] if number < len(_REDUCTIONS) else None
        return f" reduce {op.lower()}" if isinstance(op, str) else ""

    def _strides(self, values: Sequence[Any]) -> str:
        """The strides of the tensors whose cells do not stand one after the other in memory: some libraries then take the first cells there."""
        tensors = [shards.mine(v) for _, v in parts(values) if isinstance(v, torch.Tensor)]
        apart = [t for t in tensors if t.layout == torch.strided and not t.is_contiguous()]
        return "".join([" strides", *(f" {self._tensors.text(t)}=[{','.join(map(str, t.stride()))}]" for t in apart)]) if apart else ""

    def __torch_dispatch__(self, func: Any, types: Any, args: Sequence[Any] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        if self._in_library:
            return func(*args, **kwargs)
        if shards.stand_for_others(types):
            # then PyTorch does it on the others, with this mode still on, and those operations come here
            return NotImplemented
        if getattr(func, "namespace", None) == "prim":
            # questions about a tensor, such as its device
            return func(*args, **kwargs)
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
        group = self._group(args)
        if (gpu := _gpu_of(group, [v for _, v in given])) is not None:
            self._gpus[number] = gpu
        reduction, strides = self._reduction({a.name: v for a, v in given}), self._strides([v for _, v in given])
        self._write(f"begin {number} {text} {self._group_text(group)}{reduction}{strides} @ {place}")
        out = func(*args, **kwargs)
        for work in out if isinstance(out, (list, tuple)) else [out]:
            if isinstance(work, torch.ScriptObject) and work._type().name() == "Work":
                self._works[number] = dist.Work.unbox(work)
        self._write(f"began {number} -> {self._value(out, made=True)}")
        return out


def _gpu_of(group: dist.ProcessGroup, values: Sequence[Any]) -> int | None:
    """The GPU on which an exchange runs as any other operation does, so that it is done when the GPU is. Gloo uses the CPU for it.

    PyTorch 2.16 says `nccl2`."""
    gpus = [t.device for _, t in parts(values) if isinstance(t, torch.Tensor) and t.device.type == "cuda"]
    return gpus[0].index if gpus and group._get_backend(gpus[0]).name().startswith("nccl") else None


def is_of_program(file: str) -> bool:
    """Whether the code in this file is neither of PyTorch, nor of Python, nor of this package."""
    library = file.startswith((_TORCH, "<")) or file.startswith(_PYTHON) and "site-packages" not in file
    return not library and os.path.dirname(os.path.abspath(file)) != _HERE
