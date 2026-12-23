"""`moonlet.torch`. What is logged is compared with systems by the crate moonlet-follow. Without PyTorch, only what is said then is tested."""

import struct
import subprocess
import sys

import pytest

try:
    import torch
    import torch.distributed as dist
    from torch_runs import CASES, run

    from moonlet import torch as log
except ModuleNotFoundError:
    torch = None

with_torch = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")


def test_the_package_does_not_import_it():
    code = "import sys; sys.modules['torch'] = None; import moonlet; import moonlet.torch"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=False)
    assert r.stderr.strip().endswith("ModuleNotFoundError: moonlet.torch needs PyTorch: pip install torch")


@with_torch
@pytest.mark.parametrize(
    ("version", "works"), [("2.13.1", False), ("2.14.0", True), ("2.16.0+cpu", True), ("2.17.0", False), ("3.0.0", False)]
)
def test_versions(version, works):
    if works:
        log._check_version(version)
    else:
        with pytest.raises(ImportError, match=f"works with PyTorch 2.14 to 2.16, and this is {version}. It needs TorchDispatchMode"):
            log._check_version(version)


def lines(tmp_path):
    return [line.split(" @ ")[0] for line in (tmp_path / "rank0.log").read_text().splitlines()[3:]]


@with_torch
def test_tensors(tmp_path):
    a = torch.ones(2, 3)
    with log.Log(tmp_path) as out:
        out.input("a", a, start=[0, 0], axes=["tok", "k"])
        b = a.t()
        b.mul_(2)
        out.result(b)
    assert lines(tmp_path) == [
        "input a %0:float32[2,3]&0 at [0,0] axes tok,k",
        "aten::t(self=%0) -> %1:float32[3,2]&0",
        "aten::mul_(self=!%1, other=2) -> %1",
        "result %1",
        "finished",
    ]


@with_torch
def test_numbers_in_tensors(tmp_path):
    a, w = torch.ones(2), torch.tensor(7.0)
    with log.Log(tmp_path) as out:
        out.input("a", a)
        out.input("w", w)
        for t in [0.5, 3, [-torch.inf], True, 1j, [1.0, 2.0], []]:
            torch.tensor(t)
        torch.tensor(0.1, dtype=torch.bfloat16)
        w.detach().clone()
        torch.tensor(w.item())
    assert lines(tmp_path) == [
        "input a %0:float32[2]&0",
        "input w %1:float32[]&1",
        "aten::lift_fresh(self=%2:float32[]&2, value=0.5) -> %2",
        "aten::lift_fresh(self=%3:int64[]&3, value=3) -> %3",
        "aten::lift_fresh(self=%4:float32[1]&4, value=-inf) -> %4",
        # only numbers, and only one
        "aten::lift_fresh(self=%5:bool[]&5) -> %5",
        "aten::lift_fresh(self=%6:complex64[]&6) -> %6",
        "aten::lift_fresh(self=%7:float32[2]&7) -> %7",
        "aten::lift_fresh(self=%8:float32[0]&8) -> %8",
        "aten::lift_fresh(self=%9:bfloat16[]&9, value=0.10009765625) -> %9",
        # the cell of an input is written only if the program asks for it
        "aten::detach(self=%1) -> %10:float32[]&1",
        "aten::clone(self=%10, memory_format=none) -> %11:float32[]&10",
        "aten::_local_scalar_dense(self=%1) -> 7.0",
        "aten::lift_fresh(self=%12:float32[]&11, value=7.0) -> %12",
        "finished",
    ]


@with_torch
def test_the_line_of_the_result(tmp_path):
    with log.Log(tmp_path) as out:
        here = sys._getframe().f_lineno + 1
        out.result(torch.ones(1))
    text = (tmp_path / "rank0.log").read_text()
    assert f"result %0 @ test_torch.py:{here}\n" in text


@with_torch
def test_nothing_is_kept_and_no_number_comes_back(tmp_path):
    a = torch.ones(1000)
    with log.Log(tmp_path) as out:
        for _ in range(3000):
            a + a
        assert len(out._numbers) == 1
        assert len(out._memories) <= 1001
    made = [line.split(" -> ")[1] for line in lines(tmp_path) if "->" in line]
    assert len(set(made)) == 3000


@with_torch
def test_other_cells_make_another_tensor(tmp_path):
    a = torch.arange(6.0)
    b = a[:3]
    with log.Log(tmp_path) as out:
        out.result(b)
        b.data = a[3:]
        out.result(b)
    first, _, second, _ = lines(tmp_path)
    assert (first, second) == ("result %0:float32[3]&0", "result %3:float32[3]&0")


@with_torch
def test_all_is_put_back(tmp_path):
    before = dict(vars(torch.Tensor)), dict(vars(dist.Work))
    with pytest.raises(ValueError, match="stop"), log.Log(tmp_path):
        raise ValueError("stop\nhere")
    assert (dict(vars(torch.Tensor)), dict(vars(dist.Work))) == before
    assert lines(tmp_path) == ["stopped ValueError: stop here"]


@with_torch
def test_one_at_a_time(tmp_path):
    with log.Log(tmp_path), pytest.raises(RuntimeError, match="another log is open"), log.Log(tmp_path / "b"):
        pass
    with pytest.raises(RuntimeError, match="the log is not open"):
        log.Log(tmp_path).result(torch.ones(1))


@with_torch
@pytest.mark.parametrize("name", ["product/right", "product/functional", "product/async and wait"])
def test_a_run(name):
    values, logs = run(name)
    assert (values, len(logs)) == ("right", CASES[name][1])
    assert all("waited 0\n" in text or "_wrap_tensor_autograd" in text for text in logs)


@with_torch
@pytest.mark.parametrize(
    ("dtype", "kind", "code"), [("float64", "<f8", "d"), ("bfloat16", "<f4", "f"), ("float16", "<f2", "e"), ("int32", "<i4", "i")]
)
def test_cells(tmp_path, dtype, kind, code):
    a = torch.arange(6, dtype=getattr(torch, dtype)).view(2, 3)
    with log.Log(tmp_path, cells=True) as out:
        out.input("a", a.t())
    file = (tmp_path / "rank0.a.npy").read_bytes()
    start = 10 + int.from_bytes(file[8:10], "little")
    assert (file[:8], start % 64, file[start - 1 : start]) == (b"\x93NUMPY\x01\x00", 0, b"\n")
    assert eval(file[10:start]) == {"descr": kind, "fortran_order": False, "shape": (3, 2)}
    assert struct.unpack(f"<6{code}", file[start:]) == (0, 3, 1, 4, 2, 5)
    # reading the cells is not in the log
    assert len(lines(tmp_path)) == 3


@with_torch
def test_cells_that_cannot_be_written(tmp_path):
    with log.Log(tmp_path, cells=True) as out, pytest.raises(TypeError, match=r"type torch\.bool cannot be written"):
        out.input("a", torch.ones(2, dtype=torch.bool))
