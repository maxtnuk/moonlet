"""`Hardware.measure`: what it computes from the times, with a device that has none of its own. There is no GPU where these tests run."""

import subprocess
import sys
from dataclasses import replace

import pytest

from moonlet._measure import LEAST, MIB, OWN, SHORT, speeds
from moonlet.cost import Hardware

GIB = 1024 * MIB


class Made:
    """A device with speeds that are known, and what was asked of it."""

    name = "Made 1"
    program = "nothing"

    def __init__(self, free=8 * GIB, cell=4, muls=5e12):
        self._free, self.cell, self.muls = free, cell, muls
        self.asked = []

    def free(self):
        return self._free

    def warm(self, n):
        self.asked.append(("warm", n))

    def seconds(self, kind, *shape):
        self.asked.append((kind, *shape))
        if kind == "matmul":
            return shape[0] ** 3 / self.muls
        cells = shape[0] * shape[1]
        return cells * self.cell * {"add": 3 / 3e11, "div": 3 / 2e11}.get(kind, 2 / 1e11)

    def across(self, kind, *shape):
        self.asked.append((f"across {kind}", *shape))
        return self.seconds(kind, *shape) + shape[0] * 4e-7

    def short(self, kind, n):
        self.asked.append((f"short {kind}", n))
        return 1e-6 * (1 + SHORT.index(kind))


def test_the_speeds():
    device = Made()
    s = speeds(device, "f32", "2026-12-25")
    assert (s.muls_per_s, s.memory_bytes_per_s, s.start) == (5e12, 3e11, 4e-6)
    assert s.bytes_per_s == {k: 2e11 if k == "div" else 1e11 for k in OWN}
    assert s.step == {"softmax": 4e-7} and ("across softmax", 4096, 1024) in device.asked
    assert device.asked[:3] == [("warm", 4096), ("matmul", 4096), ("add", 16384, 8192)]
    assert "Made 1, f32, measured with nothing on 2026-12-25\n" in s.about and "4096 x 4096 x 4096, the others of 16384 x 8192" in s.about


@pytest.mark.parametrize(
    "free, cell, product, rows",
    [
        (8 * GIB, 4, 4096, 16384),
        (3 * GIB, 4, 4096, 16384),
        (3 * GIB - 1, 4, 4096, 8192),
        (6 * LEAST, 4, 4096, 2048),
        (6 * LEAST, 8, 2048, 1024),
        (8 * GIB, 2, 4096, 32768),
    ],
)
def test_sizes_that_fit(free, cell, product, rows):
    device = Made(free, cell)
    speeds(device, "", "")
    assert device.asked[1:3] == [("matmul", product), ("add", rows, 8192)]
    # two that are read, and one that is written
    assert 3 * rows * 8192 * cell <= free / 2


def test_too_little_memory():
    device = Made(6 * LEAST - 1)
    with pytest.raises(RuntimeError, match=r"^Made 1 has 383 MiB of free memory, and measuring needs 384 MiB.*close other programs"):
        speeds(device, "f32", "")
    assert not device.asked


def test_a_slow_product_gets_smaller():
    """As that of `f64` on a GPU for games: 4096³ in 0.34 s, and 2048³ in 0.043 s."""
    device = Made(muls=2e11)
    assert speeds(device, "f64", "").muls_per_s == 2e11
    assert [a for a in device.asked if a[0] == "matmul"] == [("matmul", 4096), ("matmul", 2048)]
    assert ("short matmul", 2048) in device.asked


def hardware(s):
    return Hardware(s.muls_per_s, s.memory_bytes_per_s, {}, s.bytes_per_s, s.start, s.step, _measured=s)


def test_only_measured_numbers_are_said_to_be_measured():
    s = speeds(Made(), "f32", "2026-12-25")
    gpu = hardware(s)
    own = gpu.bytes_per_s
    assert gpu.about == s.about and Hardware(1, 1).about == ""
    # all that was measured still has its number
    for more in ({"step": {**gpu.step, "rmsnorm": 1e-9}}, {"latency": {"pcie": 1e-6}}, {"bytes_per_s": {**own, "load": 1e9}}):
        assert replace(gpu, **more).about == s.about
    without = {k: x for k, x in own.items() if k != "silu"}
    for other in (
        {"muls_per_s": 1.0},
        {"memory_bytes_per_s": 1.0},
        {"start": 0},
        {"step": {}},
        {"bytes_per_s": {**own, "silu": 1.0}},
        {"bytes_per_s": without},
    ):
        assert replace(gpu, **other).about == ""


def test_save(tmp_path):
    file = tmp_path / "a.constants"
    s = speeds(Made(), "f32", "2026-12-25")
    measured = hardware(s)
    measured.save(file)
    lines = file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Made 1, f32, measured with nothing on 2026-12-25" and lines[1][0] == "#"
    assert [" ".join(line.split()) for line in lines[2:6]] == [
        "muls_per_s 5e+12",
        "memory_bytes_per_s 3e+11",
        "start 4e-06",
        "bytes_per_s.softmax 1e+11",
    ]
    assert Hardware.of(file) == measured
    more = replace(measured, latency={"pcie": 1 / 3})
    more.save(file, overwrite=True)
    assert Hardware.of(file) == more != measured
    with pytest.raises(ValueError):
        replace(measured, latency={"my link": 1.0}).save(file)
    assert Hardware.of(file) == more


def test_without_pytorch():
    """Only this function needs it, and says so."""
    code = "import sys; sys.modules['torch'] = None; from moonlet.cost import Hardware; Hardware(1, 1); print('fine'); Hardware.measure()"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=False)
    assert r.stdout == "fine\n" and r.stderr.strip().endswith("ModuleNotFoundError: `Hardware.measure` needs PyTorch: `pip install torch`")


def test_what_cannot_be_measured(monkeypatch):
    torch = pytest.importorskip("torch", reason="PyTorch is not installed")
    with pytest.raises(ValueError, match="`dtype` has to be one of `f16`, `bf16`, `f32`, `f64`, not `i32`"):
        Hardware.measure(dtype="i32")
    with pytest.raises(ValueError, match='only a GPU can be measured, as `"cuda"` or `"cuda:1"`, not `cpu`'):
        Hardware.measure("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="finds no GPU here"):
        Hardware.measure()


def test_pytorch_has_every_operation():
    torch = pytest.importorskip("torch", reason="PyTorch is not installed")
    runs = pytest.importorskip("moonlet._measure_torch")
    a = torch.rand(4, 4)
    for kind in {"matmul", "add", *OWN, *SHORT}:
        made = runs.ON_ONE[kind](a) if kind in runs.ON_ONE else runs.ON_TWO[kind](a, a)
        assert made.shape == ((8, 4) if kind == "join" else (4, 4)), kind
