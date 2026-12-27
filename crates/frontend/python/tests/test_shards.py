"""The pieces of a `DTensor`, which `moonlet.torch` records."""

import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is not installed")

import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from moonlet.torch import Recorder
from moonlet.torch import _shards as shards

R, S0, S1 = Replicate(), Shard(0), Shard(1)


@pytest.mark.parametrize(
    ("shape", "mesh", "at", "placements", "piece", "start"),
    [
        ((8, 4), (2,), (1,), [S0], (4, 4), [4, 0]),
        ((8, 4), (2,), (1,), [R], (8, 4), [0, 0]),
        # as torch.chunk: 2, 2, 1 and 0 rows
        ((5, 4), (4,), (1,), [S0], (2, 4), [2, 0]),
        ((5, 4), (4,), (2,), [S0], (1, 4), [4, 0]),
        ((5, 4), (4,), (3,), [S0], (0, 4), [5, 0]),
        # two axes of a mesh, for two axes of the tensor or for one: 3 and 2 rows, and then 2, 1, 1 and 1
        ((8, 4), (2, 2), (1, 0), [S0, S1], (4, 2), [4, 0]),
        ((8, 4), (2, 2), (1, 0), [R, S1], (8, 2), [0, 0]),
        ((5, 4), (2, 2), (0, 1), [S0, S0], (1, 4), [2, 0]),
        ((5, 4), (2, 2), (1, 1), [S0, S0], (1, 4), [4, 0]),
        # divided by the second axis of the mesh first
        ((8, 4), (2, 2), (1, 0), [_StridedShard(0, split_factor=2), S0], (2, 4), [2, 0]),
        ((8, 4), (2, 2), (1, 0), [_StridedShard(0, split_factor=2), R], (4, 4), "its piece has cells that are not next to one another"),
        ((8, 4), (2,), (0,), [S0], (3, 4), "its piece has the shape `[3, 4]`, and PyTorch would divide it into others"),
        ((8, 4), (2, 2), (0, 0), [S0, Partial()], (4, 4), "it is a part of a sum (`Partial`)"),
        ((8, 4), (2,), None, [S0], (0,), "this rank is not in its mesh"),
    ],
)
def test_where_a_piece_is(shape, mesh, at, placements, piece, start):
    mesh = SimpleNamespace(shape=mesh, get_coordinate=lambda: at)
    t = SimpleNamespace(shape=shape, device_mesh=mesh, placements=placements, _local_tensor=torch.empty(piece))
    assert shards.place(t) == (start if isinstance(start, str) else (start, list(shape)))


@pytest.mark.parametrize(
    ("start", "whole", "wrong"),
    [
        ([8, 0], [16, 4], None),
        ([16, 0], [24, 4], None),
        (None, [16, 4], "`gate`: `whole=[16, 4]` also needs `start=`"),
        ([8], [16, 4], "`gate`: the tensor has 2 dimensions, `start=[8]` has 1, and `whole=[16, 4]` has 2"),
        ([8, 0], [16], "`gate`: the tensor has 2 dimensions, `start=[8, 0]` has 2, and `whole=[16]` has 1"),
        ([9, 0], [16, 4], "`gate`: in dimension 0, 8 cells from 9 on are not in a whole of 16. Leave `whole=` out"),
        ([8, -1], [16, 4], "`gate`: in dimension 1, 4 cells from -1 on are not in a whole of 4"),
    ],
)
def test_the_whole_that_a_program_says(tmp_path, start, whole, wrong):
    gate = torch.ones(8, 4)
    with Recorder(tmp_path) as rec:
        if wrong:
            with pytest.raises(ValueError, match=re.escape(wrong)):
                rec.input("gate", gate, start=start, whole=whole)
        else:
            rec.input("gate", gate, start=start, whole=whole, axes=["ffn", "hidden"])
    said = f"input gate %0:float32[8,4]&0 at [{start[0]},0] of [{whole[0]},4] axes ffn,hidden" if not wrong else None
    assert lines(tmp_path) == ([said] if said else []) + ["finished"]


@pytest.fixture
def mesh(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    yield DeviceMesh("cpu", [0])
    dist.destroy_process_group()


def lines(folder):
    return [line.split(" @ ")[0] for line in (folder / "rank0.rec").read_text().splitlines()[3:]]


def test_operations_are_those_on_the_pieces(tmp_path, mesh):
    w = distribute_tensor(torch.ones(2, 3), mesh, [S0])
    with torch.no_grad(), Recorder(tmp_path) as rec:
        rec.call(lambda w: (w * 2).to_local(), w)
    assert lines(tmp_path) == [
        "input w %0:float32[2,3]&0 at [0,0] of [2,3]",
        "aten::mul(self=%0, other=2) -> %1:float32[2,3]&1",
        "result %1",
        "finished",
    ]


def test_said_by_hand(tmp_path, mesh):
    w = distribute_tensor(torch.ones(2, 3), mesh, [S0])
    with Recorder(tmp_path) as rec:
        rec.input("w", w)
        rec.input("v", w, start=[4, 0], axes=["tok", "k"])
        rec.result(w)
    assert lines(tmp_path)[:3] == ["input w %0:float32[2,3]&0 at [0,0] of [2,3]", "input v %0 at [4,0] axes tok,k", "result %0"]


def test_a_part_of_a_sum_is_no_input(tmp_path, mesh):
    w = DTensor.from_local(torch.ones(2, 3), mesh, [Partial()])
    with torch.no_grad(), Recorder(tmp_path) as rec:
        with pytest.raises(ValueError, match=r"the piece that this rank has of `w` cannot be said: it is a part of a sum \(`Partial`\)"):
            rec.input("w", w)
        with pytest.warns(UserWarning, match=r"`w` is not an input in the recording: it is a part of a sum \(`Partial`\)"):
            rec.call(lambda w: (w * 2).to_local(), w)
    assert not any(line.startswith("input") for line in lines(tmp_path))
