"""Runs a program as each rank, one after the other, with tensors that have no cells."""

from __future__ import annotations

import functools
import logging
import os
import pickle
import sys
import traceback
import warnings
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any

import torch
import torch.distributed as dist

# this import makes the backend "fake" known
import torch.testing._internal.distributed.fake_pg
from torch._subclasses import fake_tensor
from torch.distributed import device_mesh
from torch.utils._python_dispatch import _disable_current_modes

from ._inputs import parts
from ._recorder import is_of_program

_REAL = "a dry run has tensors without cells"
_RECORD = "take it from a shape or an argument, or else record this program on devices"

_NO_DEVICE = (
    "not linked with support for",
    "not compiled with CUDA enabled",
    "has no attribute '_cuda_",
    "No CUDA GPUs are available",
    "No NVIDIA GPUs",
)


def dry_run(main: Callable[[], object], ranks: int) -> None:
    """Call `main()` once as each rank, without devices, communication or the cells of any tensor.

        def main():
            dist.init_process_group("gloo")
            with Recorder("run") as rec:
                …

        dry_run(main, ranks=4)
        print(plan.follow("run"))

    `main` is what each rank would run with `torchrun`. Rank 0 comes last, so it can compare after a `dist.barrier()`. The process group is there
    already, and `dist.init_process_group` and `dist.destroy_process_group` do nothing. Each rank is a copy of this process, so what `main` sets
    is not seen here.

    A program that needs the cells of a tensor, as `if x.sum() > 0` does, stops with an error that says where.
    """
    if ranks < 1:
        raise ValueError(f"a dry run needs at least one rank, and this is `ranks={ranks}`")
    if dist.is_initialized():
        raise RuntimeError(
            "this process is a rank already, and a dry run is all ranks\n  help: call `dry_run` in a program started with `python`"
        )
    # the first one imports much of PyTorch, which each rank would do again
    _NoCells()
    for rank in reversed(range(ranks)):
        if (error := _in_a_process(lambda rank=rank: _as_rank(main, rank, ranks))) is not None:
            raise error


class _NoCells(fake_tensor.FakeTensorMode):
    """The tensors without cells of PyTorch, which still know the number in `torch.tensor(4)`, but not after another rank could change it."""

    def __init__(self) -> None:
        super().__init__(allow_non_fake_inputs=True)
        self._old: dict[int, torch.UntypedStorage] = {}
        """The memory of tensors with cells that the program wrote to. Nothing was computed, so they still have the cells from before."""

    def is_old(self, t: torch.Tensor) -> bool:
        return not isinstance(t, fake_tensor.FakeTensor) and bool(self._old) and t.untyped_storage()._cdata in self._old

    def __torch_dispatch__(self, func: Any, types: Any, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        out = super().__torch_dispatch__(func, types, args, kwargs)
        others_write = func.namespace == "c10d" and func._schema.name != "c10d::send"
        if others_write or func._schema.is_mutable:
            written = [a.name for a in func._schema.arguments if others_write or a.alias_info is not None and a.alias_info.is_write]
            given = {**dict(zip((a.name for a in func._schema.arguments), args, strict=False)), **kwargs}
            for _, t in parts([given[name] for name in written if name in given]):
                if not isinstance(t, torch.Tensor):
                    continue
                if not isinstance(t, fake_tensor.FakeTensor):
                    self._old[t.untyped_storage()._cdata] = t.untyped_storage()
                elif others_write:
                    # a number in a tensor without axes is forgotten only if the version changes
                    torch.autograd.graph.increment_version(t)
                    if t.constant is not None:
                        self.fake_tensor_converter.invalidate_constant_aliases(t.constant)
        return out


def _in_a_process(run: Callable[[], BaseException | None]) -> BaseException | None:
    """Call it in a copy of this process, because programs keep their rank and their groups in global variables."""
    read, write = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    with warnings.catch_warnings():
        # Python warns of threads, which the copy does not have. Without cells nothing is computed in threads
        warnings.simplefilter("ignore", DeprecationWarning)
        process = os.fork()
    if process == 0:
        try:
            os.close(read)
            error = run()
            with open(write, "wb") as file:
                file.write(_packed(error))
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(0)
    os.close(write)
    with open(read, "rb") as file:
        packed = file.read()
    _, status = os.waitpid(process, 0)
    return (
        pickle.loads(packed)
        if packed
        else RuntimeError(f"a rank of the dry run ended too early, with the status {os.waitstatus_to_exitcode(status)}")
    )


def _packed(error: BaseException | None) -> bytes:
    try:
        packed = pickle.dumps(error)
        pickle.loads(packed)
    except Exception:  # noqa: BLE001 (an error of any library, and how it is packed is its own code)
        other = RuntimeError(f"{type(error).__name__}: {error}")
        other.__notes__ = getattr(error, "__notes__", [])
        return pickle.dumps(other)
    return packed


def _as_rank(main: Callable[[], object], rank: int, ranks: int) -> BaseException | None:
    """Nothing is put back, because this process ends afterwards."""

    def nothing(*_: Any, **__: Any) -> None:
        pass

    def new_group(*args: Any, **given: Any) -> Any:
        return make_group(*args, **{**given, "backend": None})

    def reads(method: Any) -> Any:
        @functools.wraps(method)
        def read(t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if without_cells.is_old(t):
                raise fake_tensor.DataDependentOutputException(torch.ops.aten._local_scalar_dense.default)
            return method(t, *args, **kwargs)

        return read

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(ranks), LOCAL_WORLD_SIZE=str(ranks))
    dist.init_process_group("fake", rank=rank, world_size=ranks, store=dist.HashStore())
    make_group = dist.new_group
    _everywhere(dist.init_process_group, nothing)
    _everywhere(dist.destroy_process_group, nothing)
    _everywhere(dist.new_group, new_group)
    _let_meshes_have_cells()
    without_cells = _NoCells()
    for name in ("tolist", "numpy", "__array__"):
        setattr(torch.Tensor, name, reads(getattr(torch.Tensor, name)))
    # it writes of each operation that stops, and the error says so too
    logging.getLogger(fake_tensor.__name__).disabled = True
    warnings.filterwarnings("ignore", "Accessing the data pointer of FakeTensor")
    try:
        with torch.no_grad(), without_cells:
            main()
    except SystemExit as error:
        return error if error.code else None
    except BaseException as error:  # noqa: BLE001 (it is raised again in the process that called)
        if (text := _why(error)) is not None:
            return RuntimeError(f"rank {rank}: {text}")
        error.add_note(f"in a dry run, as rank {rank} of {ranks}:\n{''.join(traceback.format_tb(error.__traceback__))}")
        return error
    return None


def _everywhere(old: Any, new: Any) -> None:
    """Also where a program has it from `from torch.distributed import …`."""
    for module in list(sys.modules.values()):
        names = getattr(module, "__dict__", {})
        for name in [name for name, value in list(names.items()) if value is old]:
            names[name] = new


def _let_meshes_have_cells() -> None:
    """A `DeviceMesh` keeps the numbers of the ranks in a tensor, and reads them."""

    def with_cells(function: Any) -> Any:
        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            with _disable_current_modes():
                return function(*args, **kwargs)

        return call

    _everywhere(device_mesh.init_device_mesh, with_cells(device_mesh.init_device_mesh))
    for name, of in list(vars(device_mesh.DeviceMesh).items()):
        if isinstance(of, property):
            setattr(device_mesh.DeviceMesh, name, property(with_cells(of.fget)))
        elif isinstance(of, (staticmethod, classmethod)):
            setattr(device_mesh.DeviceMesh, name, type(of)(with_cells(of.__func__)))
        elif callable(of) and not isinstance(of, type):
            setattr(device_mesh.DeviceMesh, name, with_cells(of))


def _why(error: BaseException) -> str | None:
    """What a dry run cannot do, if that is why the program stopped, and how to go on."""
    at, called = _where(error.__traceback__)
    if isinstance(error, fake_tensor.DataDependentOutputException):
        if "_object" in called:
            return f"{at} exchanges Python objects with `{called}`, and a dry run has no other ranks\n  help: {_RECORD}"
        return f"{at} reads a number from a tensor, and {_REAL}\n  help: {_RECORD}"
    if isinstance(error, TypeError) and "FakeTensor.__format__" in str(error):
        return f"{at} writes the number of a tensor into a text, and {_REAL}\n  help: leave it out of a dry run, or else record this program on devices"
    if isinstance(error, fake_tensor.DynamicOutputShapeException):
        return f"{at} makes a tensor whose shape depends on cells, with `{error.func}`, and {_REAL}\n  help: {_RECORD}"
    if isinstance(error, (fake_tensor.UnsupportedOperatorException, fake_tensor.UnsupportedFakeTensorException)):
        return f"{at} does what PyTorch cannot do without cells: {error}\n  help: record this program on devices"
    if isinstance(error, RuntimeError) and "numpy() is not supported for tensor subclasses" in str(error):
        return f"{at} gives a tensor to NumPy, and {_REAL}\n  help: compute it with PyTorch, or else record this program on devices"
    if isinstance(error, (RuntimeError, AssertionError, AttributeError)) and any(text in str(error) for text in _NO_DEVICE):
        return f"{at} uses a device that this PyTorch does not have\n  help: take the device as an argument, and give `cpu` in a dry run"
    return None


def _where(trace: TracebackType | None) -> tuple[str, str]:
    """The last line of the program, and the function that it called there."""
    frames = [(f.f_code, line) for f, line in traceback.walk_tb(trace)]
    own = [k for k, (code, _) in enumerate(frames) if is_of_program(code.co_filename)]
    if not own:
        return "the program", ""
    code, line = frames[own[-1]]
    # the functions of `torch.distributed` are within one that writes errors to a log
    called = [c.co_name for c, _ in frames[own[-1] + 1 :] if c.co_name != "wrapper"]
    return f"{os.path.basename(code.co_filename)}:{line}", called[0] if called else ""
