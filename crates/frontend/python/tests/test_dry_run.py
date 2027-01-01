"""`moonlet.torch.dry_run`: what it finds in programs that run nowhere, and what it says of a program that needs cells."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from moonlet.model import Plan

try:
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    from moonlet.torch import Recorder, dry_run
except ModuleNotFoundError:
    torch = None

pytestmark = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")

EXAMPLES = Path(__file__).parents[4] / "examples"


def line_of(function: Callable[..., object], text: str) -> str:
    """Where `text` is in this file, as the messages write it."""
    first = function.__code__.co_firstlineno
    lines = Path(__file__).read_text(encoding="utf-8").splitlines()
    return f"{Path(__file__).name}:{next(k for k in range(first, len(lines) + 1) if text in lines[k - 1])}"


# what it finds

MATCHES = "matches, if the inputs have the cells that the plan says"


def half_of_a_matmul(rec: Recorder) -> None:
    x, W = torch.zeros(8, 2, dtype=torch.float64), torch.zeros(2, 16, dtype=torch.float64)
    rec.input("x", x, [0, 2 * dist.get_rank()])
    rec.input("W", W, [2 * dist.get_rank(), 0])
    y = x @ W
    dist.all_reduce(y)
    rec.result(y)


def test_rank_0_can_compare_after_a_barrier(tmp_path: Path) -> None:
    def main() -> None:
        dist.init_process_group("gloo")
        with Recorder(tmp_path) as rec:
            half_of_a_matmul(rec)
        dist.barrier()
        if dist.get_rank() == 0:
            (tmp_path / "answer.txt").write_text(str(plan.follow(tmp_path)), encoding="utf-8")

    plan = Plan.of(EXAMPLES / "matmul-2-chips.system.moonlet")
    dry_run(main, ranks=2)
    assert "matches, if the inputs have the cells that the run says" in (tmp_path / "answer.txt").read_text(encoding="utf-8")


def test_a_tensor_over_a_mesh(tmp_path: Path) -> None:
    def main() -> None:
        mesh = init_device_mesh("cpu", (2,))
        with Recorder(tmp_path):
            x = DTensor.from_local(torch.zeros(5, 4), mesh, [Shard(1)])
            W = DTensor.from_local(torch.zeros(4, 6), mesh, [Shard(0)])
            assert (x @ W).full_tensor().shape == (5, 6)

    dry_run(main, ranks=2)
    for file in tmp_path.iterdir():
        assert " reduce sum " in file.read_text(encoding="utf-8")


def test_an_answer_with_the_inputs_needs_cells(tmp_path: Path) -> None:
    def main() -> None:
        with Recorder(tmp_path, cells=True) as rec:
            half_of_a_matmul(rec)

    dry_run(main, ranks=2)
    plan = Plan.of(EXAMPLES / "matmul-2-chips.system.moonlet")
    found = str(plan.follow(tmp_path, inputs=EXAMPLES / "matmul-2-chips.inputs"))
    assert "did not write the cells of `x`" in found
    assert "help: " in found


# what it cannot see


def branch(x: torch.Tensor) -> None:
    if x.sum() > 0:  # here
        x.add_(1)


def length(x: torch.Tensor) -> None:
    torch.nonzero(x)  # here


def to_numpy(x: torch.Tensor) -> None:
    x.numpy()  # here


def to_a_list(x: torch.Tensor) -> None:
    x.tolist()  # here


def in_a_text(x: torch.Tensor) -> None:
    f"{x[0, 0]:.2f}"  # here


def objects(_: torch.Tensor) -> None:
    dist.all_gather_object([None, None], "a")  # here


def elsewhere(x: torch.Tensor) -> None:
    x.cuda()  # here


NO_CELLS = "and a dry run has tensors without cells"
RECORD = "or else record this program on devices"


@pytest.mark.parametrize(
    ("program", "what", "how"),
    [
        (branch, f"reads a number from a tensor, {NO_CELLS}", RECORD),
        (length, f"makes a tensor whose shape depends on cells, with `aten.nonzero.default`, {NO_CELLS}", RECORD),
        (to_numpy, f"gives a tensor to NumPy, {NO_CELLS}", RECORD),
        (to_a_list, f"reads a number from a tensor, {NO_CELLS}", RECORD),
        (in_a_text, f"writes the number of a tensor into a text, {NO_CELLS}", RECORD),
        (objects, "exchanges Python objects with `all_gather_object`, and a dry run has no other ranks", RECORD),
        pytest.param(
            elsewhere,
            "uses a device that this PyTorch does not have",
            "give `cpu` in a dry run",
            marks=pytest.mark.skipif(torch is not None and torch.cuda.is_available(), reason="has the device"),
        ),
    ],
)
def test_it_says_where_a_program_needs_cells(program: Callable[[torch.Tensor], None], what: str, how: str) -> None:
    with pytest.raises(RuntimeError) as error:
        dry_run(lambda: program(torch.zeros(2, 3)), ranks=2)
    first, second = str(error.value).split("\n")
    assert first == f"rank 1: {line_of(program, '# here')} {what}"
    assert second.startswith("  help: ")
    assert second.endswith(how)


def reduced(n: torch.Tensor) -> None:
    dist.all_reduce(n)


def waited(n: torch.Tensor) -> None:
    dist.broadcast(n, 0, async_op=True).wait()


def through_a_view(n: torch.Tensor) -> None:
    dist.broadcast(n.view(-1), 0)


@pytest.mark.parametrize("shape", [(), (1,)])
@pytest.mark.parametrize("change", [reduced, waited, through_a_view])
@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_a_number_from_another_rank_is_not_the_one_from_before(
    change: Callable[[torch.Tensor], None], shape: tuple[int, ...], mode: str
) -> None:
    def main() -> None:
        with getattr(torch, mode)():
            n = torch.full(shape, 3)
            change(n)
            torch.zeros(int(n))

    with pytest.raises(RuntimeError, match="reads a number from a tensor"):
        dry_run(main, ranks=2)


def test_a_tensor_from_outside_that_was_written_to_has_no_cells_any_more() -> None:
    sizes = torch.tensor([3, 4])

    def reads() -> None:
        assert sizes.tolist() == [3, 4]

    def writes() -> None:
        sizes.add_(1)
        sizes.tolist()

    dry_run(reads, ranks=2)
    with pytest.raises(RuntimeError, match="reads a number from a tensor"):
        dry_run(writes, ranks=2)
    assert sizes.tolist() == [3, 4]


def test_a_number_that_no_rank_changed_is_known() -> None:
    def main() -> None:
        n = torch.tensor(3)
        n.add_(1)
        assert int(n) == 4

    dry_run(main, ranks=2)


# the ranks


def test_each_rank_is_a_process_and_rank_0_is_the_last(tmp_path: Path) -> None:
    def main() -> None:
        dist.init_process_group("nccl")
        half = dist.new_group([0, 1], backend="nccl")
        with (tmp_path / "ranks").open("a", encoding="utf-8") as file:
            file.write(f"{dist.get_rank()} of {dist.get_world_size()}, {dist.get_rank(half)}\n")
        dist.destroy_process_group()
        sys.exit(0)

    dry_run(main, ranks=3)
    assert (tmp_path / "ranks").read_text(encoding="utf-8") == "2 of 3, -1\n1 of 3, 1\n0 of 3, 0\n"
    assert not dist.is_initialized()


def test_an_error_of_the_program_stays_the_same() -> None:
    def main() -> None:
        raise KeyError("x")  # here

    with pytest.raises(KeyError, match="x") as error:
        dry_run(main, ranks=2)
    assert "in a dry run, as rank 1 of 2:" in error.value.__notes__[0]
    assert f"line {line_of(main, '# here').split(':')[1]}" in error.value.__notes__[0]


def test_a_rank_that_ends_the_process() -> None:
    with pytest.raises(RuntimeError, match="a rank of the dry run ended too early, with the status 7"):
        dry_run(lambda: os._exit(7), ranks=2)
    with pytest.raises(SystemExit, match="3"):
        dry_run(lambda: sys.exit(3), ranks=2)


def test_no_ranks() -> None:
    with pytest.raises(ValueError, match=re.escape("a dry run needs at least one rank, and this is `ranks=0`")):
        dry_run(lambda: None, ranks=0)
