"""`moonlet.torch`. What is recorded is compared with systems by the crate moonlet-follow. Without PyTorch, only what is said then is tested."""

import os
import struct
import subprocess
import sys
import threading

import pytest

try:
    import torch
    import torch.distributed as dist
    from torch_runs import CASES, run

    from moonlet import torch as recording
except ModuleNotFoundError:
    torch = None

with_torch = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")


def test_the_package_does_not_import_it():
    code = "import sys; sys.modules['torch'] = None; import moonlet; import moonlet.torch"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=False)
    assert r.stderr.strip().endswith("ModuleNotFoundError: `moonlet.torch` needs PyTorch: `pip install torch`")


@with_torch
@pytest.mark.parametrize(
    ("version", "works"), [("2.13.1", False), ("2.14.0", True), ("2.16.0+cpu", True), ("2.17.0", False), ("3.0.0", False)]
)
def test_versions(version, works):
    if works:
        recording._check_version(version)
    else:
        with pytest.raises(ImportError, match=f"works with PyTorch 2.14 to 2.16, and this is {version}. It needs `TorchDispatchMode"):
            recording._check_version(version)


def lines(tmp_path):
    return [line.split(" @ ")[0] for line in (tmp_path / "rank0.rec").read_text().splitlines()[3:]]


@with_torch
def test_tensors(tmp_path):
    a = torch.ones(2, 3)
    with recording.Recorder(tmp_path) as out:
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
    with recording.Recorder(tmp_path) as out:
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
        # a value is written only for one number: not for bool or complex, and not for several cells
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
def test_numbers_on_another_device(tmp_path):
    """The cells of the device `meta` cannot be read at all."""
    before = torch.tensor
    with recording.Recorder(tmp_path):
        for t in [0.1, [[3]], [1.0, 2.0], True]:
            torch.tensor(t, device="meta")
        torch.tensor(data=0.1, dtype=torch.bfloat16, device="meta")
    assert torch.tensor is before
    values = [line.split("value=")[1].split(")")[0] if "value=" in line else "" for line in lines(tmp_path)[:-1]]
    assert values == ["0.10000000149011612", "3", "", "", "0.10009765625"]


@with_torch
def test_the_line_of_the_result(tmp_path):
    with recording.Recorder(tmp_path) as out:
        here = sys._getframe().f_lineno + 1
        out.result(torch.ones(1))
    text = (tmp_path / "rank0.rec").read_text()
    assert f"result %0 @ test_torch.py:{here}\n" in text


@with_torch
def test_nothing_is_kept_and_no_number_comes_back(tmp_path):
    a = torch.ones(1000)
    with recording.Recorder(tmp_path) as out:
        for _ in range(3000):
            a + a
        assert len(out._tensors._numbers) == 1
        assert len(out._tensors._memories) <= 1001
    made = [line.split(" -> ")[1] for line in lines(tmp_path) if "->" in line]
    assert len(set(made)) == 3000


@with_torch
def test_other_cells_make_another_tensor(tmp_path):
    a = torch.arange(6.0)
    b = a[:3]
    with recording.Recorder(tmp_path) as out:
        out.result(b)
        b.data = a[3:]
        out.result(b)
    first, _, second, _ = lines(tmp_path)
    assert (first, second) == ("result %0:float32[3]&0", "result %3:float32[3]&0")


@with_torch
def test_all_is_put_back(tmp_path):
    before = dict(vars(torch.Tensor)), dict(vars(dist.Work))
    with pytest.raises(ValueError, match="stop"), recording.Recorder(tmp_path):
        raise ValueError("stop\nhere")
    assert (dict(vars(torch.Tensor)), dict(vars(dist.Work))) == before
    assert lines(tmp_path) == ["stopped ValueError: stop here"]


@with_torch
def test_a_log_is_its_folder(tmp_path):
    """So that `Plan.follow` can have it, but only when nothing more is written."""
    with recording.Recorder(tmp_path / "a") as out, pytest.raises(RuntimeError, match="the `Recorder` is still open"):
        os.fspath(out)
    assert os.fspath(out) == str(tmp_path / "a")


@with_torch
def test_one_at_a_time(tmp_path):
    with recording.Recorder(tmp_path), pytest.raises(RuntimeError, match="another `Recorder` is open"), recording.Recorder(tmp_path / "b"):
        pass
    with pytest.raises(RuntimeError, match="the `Recorder` is not open"):
        recording.Recorder(tmp_path).result(torch.ones(1))


@with_torch
@pytest.mark.parametrize("name", ["product/right", "product/functional", "product/async and wait"])
def test_a_run(name):
    values, texts = run(name)
    assert (values, len(texts)) == ("right", CASES[name][1])
    assert all("waited 0\n" in text or "_wrap_tensor_autograd" in text for text in texts)


@with_torch
@pytest.mark.parametrize(
    ("dtype", "kind", "code"), [("float64", "<f8", "d"), ("bfloat16", "<f4", "f"), ("float16", "<f2", "e"), ("int32", "<i4", "i")]
)
def test_cells(tmp_path, dtype, kind, code):
    a = torch.arange(6, dtype=getattr(torch, dtype)).view(2, 3)
    with recording.Recorder(tmp_path, cells=True) as out:
        out.input("a", a.t())
    file = (tmp_path / "rank0.a.npy").read_bytes()
    start = 10 + int.from_bytes(file[8:10], "little")
    assert (file[:8], start % 64, file[start - 1 : start]) == (b"\x93NUMPY\x01\x00", 0, b"\n")
    assert eval(file[10:start]) == {"descr": kind, "fortran_order": False, "shape": (3, 2)}
    assert struct.unpack(f"<6{code}", file[start:]) == (0, 3, 1, 4, 2, 5)
    # reading the cells is not in the recording
    assert len(lines(tmp_path)) == 3


@with_torch
def test_cells_that_cannot_be_written(tmp_path):
    with recording.Recorder(tmp_path, cells=True) as out, pytest.raises(TypeError, match=r"type `torch\.int8` cannot be written"):
        out.input("a", torch.ones(2, dtype=torch.int8))


@with_torch
def test_cells_of_a_mask(tmp_path):
    with recording.Recorder(tmp_path, cells=True) as out:
        out.input("a", torch.tensor([True, False, True]))
    file = (tmp_path / "rank0.a.npy").read_bytes()
    start = 10 + int.from_bytes(file[8:10], "little")
    assert eval(file[10:start])["descr"] == "<i4"
    assert struct.unpack("<3i", file[start:]) == (1, 0, 1)


if torch is not None:

    class Two(torch.nn.Module):
        """`tied` is `up` once more, and nothing reads `rest`."""

        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(3, 2)
            self.tied = torch.nn.Linear(3, 2, bias=False)
            self.tied.weight = self.up.weight
            self.rest = torch.nn.Parameter(torch.ones(5))
            self.register_buffer("scale", torch.ones(2), persistent=False)

        def forward(self, x, *more, shift=None, **options):
            y = self.up(x) * self.scale
            for m in [*more, *options.values()]:
                y = y + (m["part"] if isinstance(m, dict) else m)
            return y if shift is None else {"y": y, "none": None, "more": [y + shift, 3]}


def inputs(tmp_path):
    return [line.removeprefix("input ") for line in lines(tmp_path) if line.startswith("input ")]


@with_torch
def test_a_module(tmp_path):
    model = Two()
    x = torch.ones(4, 3)
    right = model(x)
    before = (dict(model._forward_hooks), dict(model._forward_pre_hooks))
    with recording.Recorder(tmp_path, model):
        y = model(x)
    # not `rest`, and `up.weight` with its first name
    assert [line.split(" ")[0] for line in inputs(tmp_path)] == ["up.weight", "up.bias", "x", "scale"]
    assert [line.split(" ")[0] for line in lines(tmp_path)[-2:]] == ["result", "finished"] and torch.equal(y, right)
    assert (dict(model._forward_hooks), dict(model._forward_pre_hooks)) == before


@with_torch
def test_all_kinds_of_arguments_and_results(tmp_path):
    model, one = Two(), torch.ones(4, 2)
    with recording.Recorder(tmp_path, model):
        model(torch.ones(4, 3), one + 1, {"part": one + 2}, shift=one, last=one + 3)
    names = [line.split(" ")[0] for line in inputs(tmp_path)]
    assert names == ["up.weight", "up.bias", "x", "scale", "more.0", "more.1.part", "last", "shift"]
    assert sum(line.startswith("result ") for line in lines(tmp_path)) == 2


@with_torch
def test_names(tmp_path):
    names = {"tied.weight": "w[out, in]", "x": "ids"}
    model, x = Two(), torch.ones(4, 3)
    with recording.Recorder(tmp_path, model, names=names):
        model(x)
    assert inputs(tmp_path)[::2] == ["w %0:float32[2,3]&0 axes out,in", "ids %3:float32[4,3]&2"]


@with_torch
@pytest.mark.parametrize(
    ("names", "says"),
    [
        (
            {"up.wieght": "w"},
            "`up.wieght` is no weight, buffer or argument. There are `x`, `rest`, `up.weight`, `up.bias`, `tied.weight`, `scale`",
        ),
        ({"up.weight": "w", "rest": "w"}, "`rest` and `up.weight` are both `w`, and they are two tensors"),
    ],
)
def test_names_that_are_wrong(tmp_path, names, says):
    model = Two()
    with pytest.raises(ValueError) as e, recording.Recorder(tmp_path, model, names=names):
        model(torch.ones(4, 3))
    assert says in str(e.value) and not model._forward_hooks


@with_torch
def test_an_argument_that_is_left_out_can_be_in_the_names(tmp_path):
    model = Two()
    with recording.Recorder(tmp_path, model, names={"shift": "s"}):
        model(torch.ones(4, 3))
    assert lines(tmp_path)[-1] == "finished"


@with_torch
def test_a_second_call(tmp_path):
    model, x = Two(), torch.ones(4, 3)
    with pytest.raises(RuntimeError, match="a recording is of one call, and this is the second one"), recording.Recorder(tmp_path, model):
        model(x)
        model(x)
    assert lines(tmp_path)[-1].startswith("stopped RuntimeError: a recording is of one call")


@with_torch
def test_a_function(tmp_path):
    model, x = Two(), torch.ones(4, 3)
    with recording.Recorder(tmp_path, model) as out:
        # what the module inside is given and gives is not that of the whole
        y = out.call(lambda ids: model(ids * 2).sum(1), x)
    names = [line.split(" ")[0] for line in inputs(tmp_path)]
    assert (y.shape, names[0]) == ((4,), "ids") and "x" not in names
    assert sum(line.startswith("result ") for line in lines(tmp_path)) == 1
    with recording.Recorder(tmp_path) as out, pytest.raises(TypeError, match="is for modules"):
        out.call(model, x)


@with_torch
def test_a_function_within_another_one(tmp_path):
    with recording.Recorder(tmp_path) as out:
        out.call(lambda a: out.call(lambda b: b + 1, a * 2) * 3, torch.ones(2))
    assert ([line.split(" ")[0] for line in inputs(tmp_path)], lines(tmp_path)[-2:]) == (["a"], ["result %3", "finished"])
    assert sum(line.startswith("result ") for line in lines(tmp_path)) == 1


@with_torch
def test_a_module_that_fails(tmp_path):
    model = Two()
    with recording.Recorder(tmp_path, model) as out:
        with pytest.raises(RuntimeError, match="mat1 and mat2"):
            model(torch.ones(4, 4))
        assert out._depth == 0
    assert not any(line.startswith("result") for line in lines(tmp_path))


def modules(tmp_path):
    return [line for line in lines(tmp_path) if line.startswith(("in ", "out "))]


@with_torch
def test_where_modules_begin_and_end(tmp_path):
    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.two = torch.nn.Sequential(Two())
            self.last = torch.nn.Identity()

        def forward(self, x):
            try:
                self.two(torch.ones(4, 4))
            except RuntimeError:
                return self.last(self.last(self.two(x)))

    model = Twice()
    with recording.Recorder(tmp_path, model):
        model(torch.ones(4, 3))
        # these are no parts of the model
        torch.nn.ReLU()(torch.ones(1))
    # `tied` is not called, and a module that raises an error ends too
    two = ["in two", "in two.0", "in two.0.up", "out two.0.up", "out two.0", "out two"]
    assert modules(tmp_path) == [*two, *two, *["in last", "out last"] * 2]
    model(torch.ones(4, 3))
    assert len(modules(tmp_path)) == 16


@with_torch
def test_a_module_in_another_thread(tmp_path):
    # its operations are not in the recording either
    model = torch.nn.Sequential(torch.nn.Identity())
    with recording.Recorder(tmp_path, model):
        other = threading.Thread(target=model[0], args=(torch.ones(1),))
        other.start()
        other.join()
    assert modules(tmp_path) == []


@with_torch
def test_without_a_model_there_are_no_modules(tmp_path):
    with recording.Recorder(tmp_path) as out:
        out.call(lambda x: Two()(x), torch.ones(4, 3))
    assert modules(tmp_path) == []


@with_torch
def test_a_module_that_looks_for_hooks(tmp_path):
    # PyTorch computes this as one operation, but not if one of the modules in it has a hook
    model = torch.nn.Sequential(torch.nn.TransformerEncoderLayer(8, 2, 16, batch_first=True)).eval()
    x = torch.ones(1, 3, 8)
    with torch.no_grad(), recording.Recorder(tmp_path, model):
        model(x)
    assert [line.split("(")[0] for line in lines(tmp_path) if line.startswith("aten::")] == ["aten::_transformer_encoder_layer_fwd"]
    assert modules(tmp_path) == ["in 0", "out 0"]


@with_torch
def test_the_model_itself_looks_for_hooks(tmp_path):
    model = torch.nn.TransformerEncoderLayer(8, 2, 16, batch_first=True).eval()
    x = torch.ones(1, 3, 8)
    with torch.no_grad(), recording.Recorder(tmp_path, model):
        model(src=x)
    assert [line.split("(")[0] for line in lines(tmp_path) if line.startswith("aten::")] == ["aten::_transformer_encoder_layer_fwd"]
    assert "src" in [line.split(" ")[0] for line in inputs(tmp_path)] and lines(tmp_path)[-2].startswith("result ")
    assert not model._forward_pre_hooks_with_kwargs


@with_torch
@pytest.mark.filterwarnings("error")
def test_a_model_that_raises(tmp_path):
    model = Two()
    with pytest.raises(RuntimeError), recording.Recorder(tmp_path, model):
        model(torch.ones(4, 7))
    assert lines(tmp_path)[-1].startswith("stopped RuntimeError: ") and not any(line.startswith("result") for line in lines(tmp_path))


@with_torch
def test_what_other_hooks_make_is_recorded(tmp_path):
    model = Two()
    hooks = [model.register_forward_pre_hook(lambda _, args: (args[0][:2],)), model.register_forward_hook(lambda _m, _a, out: out[:1])]
    with recording.Recorder(tmp_path, model):
        model(torch.ones(4, 3))
    made = [line.split(" -> ")[1].split(":")[0] for line in lines(tmp_path) if line.startswith("aten::slice")]
    assert f"x {made[0]}" in inputs(tmp_path) and lines(tmp_path)[-2].startswith(f"result {made[-1]}")
    assert list(model._forward_pre_hooks) == [hooks[0].id]


@with_torch
def test_something_that_the_log_cannot_look_into(tmp_path):
    class Out:
        pass

    with recording.Recorder(tmp_path) as out, pytest.warns(UserWarning, match="does not have the tensors of a `Out` that was returned"):
        out.call(lambda x: (x + 1, Out()), torch.ones(2))


@with_torch
def test_cells_are_those_that_are_read(tmp_path):
    model = Two()
    with torch.no_grad(), recording.Recorder(tmp_path, model, cells=True):
        model.scale.data = torch.full((2,), 7.0)
        model(torch.ones(4, 3), torch.ones(4, 2, dtype=torch.int8))
    assert struct.unpack("<2f", (tmp_path / "rank0.scale.npy").read_bytes()[-8:]) == (7, 7)
    # no such type in NumPy files here, and the run goes on
    assert "more.0" in str(inputs(tmp_path)) and not (tmp_path / "rank0.more.0.npy").exists()


@with_torch
def test_what_is_said_by_hand_counts(tmp_path):
    model = Two()
    with recording.Recorder(tmp_path, model) as out:
        out.input("w", model.up.weight, start=[0, 0])
        model(torch.ones(4, 3))
    assert [line.split(" ")[0] for line in inputs(tmp_path)] == ["w", "up.bias", "x", "scale"]


@with_torch
@pytest.mark.parametrize(
    ("said", "names", "is_"),
    [
        ("x", {}, ["x %0:float32[4,3]&0 at [4,0]"]),
        ("ids", {"x": "ids"}, ["ids %0:float32[4,3]&0 at [4,0]"]),
        # another name than that of the argument: the plan can have both
        ("y", {}, ["y %0:float32[4,3]&0 at [4,0]", "x %0"]),
    ],
)
def test_an_argument_that_is_said_by_hand(tmp_path, said, names, is_):
    model, x = Two(), torch.ones(4, 3)
    with recording.Recorder(tmp_path, model, names=names) as out:
        out.input(said, x, start=[4, 0])
        model(x)
    assert [line for line in inputs(tmp_path) if line.split(" ")[0] in ("x", "y", "ids")] == is_


@with_torch
def test_cells_with_a_default_device(tmp_path):
    x = torch.ones(3)
    with torch.device("cpu"), recording.Recorder(tmp_path, cells=True) as out:
        out.input("x", x)
        out.result(x)
    assert lines(tmp_path) == ["input x %0:float32[3]&0", "result %0", "finished"]


@with_torch
@pytest.mark.parametrize(("gpu", "waited"), [(0, ["waited 0", "waited 1"]), (1, ["waited 0"]), (None, ["waited 0"])])
def test_waiting_for_the_gpu(tmp_path, monkeypatch, gpu, waited):
    """`torch.cuda.synchronize` waits for NCCL on this GPU without any work, and neither for another GPU nor for gloo."""
    dist = torch.distributed
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("moonlet.torch._recorder._gpu_of", lambda group, values: gpu)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        x = torch.ones(4)
        with recording.Recorder(tmp_path) as out:
            dist.all_reduce(x)
            work = dist.all_reduce(x, async_op=True)
            for device in (None, "cuda", 0):
                torch.cuda.synchronize(device)
            out.result(x)
        work.wait()
    finally:
        dist.destroy_process_group()
    assert [line for line in lines(tmp_path) if line.startswith("waited")] == waited


@with_torch
def test_where_the_cells_are(tmp_path):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        with recording.Recorder(tmp_path) as out:
            whole = torch.ones(4, 6)
            out.input("x", whole)
            dist.all_reduce(whole)
            dist.all_reduce(whole[:, :4])
            dist.all_gather([torch.ones(6, 4).t()], whole.t().contiguous().t())
            out.result(whole)
    finally:
        dist.destroy_process_group()
    begun = [line.split(" group ")[1] for line in lines(tmp_path) if line.startswith("begin")]
    assert [line.split("strides ")[1] if "strides" in line else "" for line in begun] == ["", "%1=[6,1]", "%3=[1,4] %6=[1,4]"], begun


@with_torch
def test_what_a_library_does_during_wait(tmp_path):
    """Gloo ends a `reduce_scatter_tensor` with a `split` and a `copy_` of its own."""
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        x, y = torch.ones(4, 6), torch.empty(4, 6)
        with recording.Recorder(tmp_path) as out:
            out.input("x", x)
            dist.reduce_scatter_tensor(y, x)
            dist.reduce_scatter_tensor(y, x, async_op=True).wait()
            out.result(y + 1)
    finally:
        dist.destroy_process_group()
    after = lines(tmp_path)[1:]
    kinds = [line.split("(")[0].split(" ->")[0] for line in after]
    one = "c10d::_reduce_scatter_base_"
    assert kinds == [f"begin 0 {one}", "began 0", "waited 0", f"begin 1 {one}", "began 1", "waited 1", "aten::add", "result %2", "finished"]
    assert torch.equal(y, x)


@with_torch
def test_one_work_for_several_messages(tmp_path, monkeypatch):
    """`batch_isend_irecv` on NCCL: what begins between the two calls has the work that the second one returns. Gloo has neither."""
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        x, group = torch.ones(4), dist.group.WORLD
        together = dist.all_reduce(torch.ones(1), async_op=True)
        monkeypatch.setattr(dist.ProcessGroup, "_start_coalescing", lambda group, device: None)
        monkeypatch.setattr(dist.ProcessGroup, "_end_coalescing", lambda group, device: together)
        with recording.Recorder(tmp_path) as out:
            before = dist.all_reduce(x, async_op=True)
            group._start_coalescing(x.device)
            for _ in range(2):
                dist.all_reduce(x, async_op=True)
            group._end_coalescing(x.device).wait()
            before.wait()
            out.result(x)
    finally:
        dist.destroy_process_group()
    assert [line for line in lines(tmp_path) if line.startswith("waited")] == ["waited 1", "waited 2", "waited 0"]
