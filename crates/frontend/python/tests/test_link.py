"""`Link.measure`: what it computes from the times, with devices that have none of their own, and that every process gets the same answer."""

import os
import socket
import subprocess
import sys

import pytest

from moonlet._measure import FEW, MANY, link
from moonlet.cost import Link


class Made:
    """Devices with a link that is known, and the bytes that crossed it."""

    def __init__(self, bw, latency, size=2, noise=0.0):
        self.bw, self.latency, self.size, self.noise = bw, latency, size, noise
        self.crossed = []

    def seconds(self, kind, given):
        k = self.size
        crossing = given * {"all_reduce": 2 * (k - 1) / k, "all_gather": k - 1}[kind]
        self.crossed.append(round(crossing))
        # one kind takes longer than the formula says, and the other one shorter
        return self.latency + crossing / self.bw / 1e9 * {"all_reduce": 1 + self.noise, "all_gather": 1 - self.noise}[kind]


@pytest.mark.parametrize("size", [2, 3, 4, 8])
@pytest.mark.parametrize("bw, latency", [(25.5, 2.9e-5), (900, 1e-6), (0.125, 1e-4), (25.5, 0)])
def test_finds_the_numbers_of_the_formula(size, bw, latency):
    bw_found, latency_found = link(Made(bw, latency, size, noise=0.1))
    assert bw_found == pytest.approx(bw, rel=0.01) and latency_found == pytest.approx(latency, rel=0.05, abs=1e-9)


def test_a_slow_link_gets_fewer_bytes():
    fast, slow = Made(25.5, 2.9e-5), Made(0.125, 1e-4)
    link(fast)
    link(slow)
    assert max(fast.crossed) == MANY and max(slow.crossed) == 4 * FEW


def test_time_that_does_not_grow_with_the_bytes():
    with pytest.raises(RuntimeError, match="took as long as 67108864: close other programs"):
        link(Made(float("inf"), 1e-5))


def test_without_pytorch():
    code = "import sys; sys.modules['torch'] = None; from moonlet.cost import Link; print(Link(1, 1)); Link.measure()"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=False)
    assert r.stdout == "Link(bw=1, latency=1)\n" and r.stderr.strip().endswith(
        "ModuleNotFoundError: `Link.measure` needs PyTorch: `pip install torch`"
    )


def test_without_other_processes(monkeypatch):
    pytest.importorskip("torch", reason="PyTorch is not installed")
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(RuntimeError, match="needs a process for each device: `torchrun --nproc-per-node 2"):
        Link.measure()


# a second measurement in the same program, and processes that only wait. The times are made up, or a busy computer would give any number: rank 1
# takes twice as long as rank 0, and rank 2 three times
PROGRAM = """
import os
from moonlet import _link_torch
from moonlet.cost import Link

class Group(_link_torch.Group):
    def seconds(self, kind, given):
        self.given = given
        return super().seconds(kind, given)

    def _row_cpu(self, run):
        run()
        return _link_torch.ROW * (1e-4 + self.given * 1e-9) * (1 + int(os.environ["RANK"]))

_link_torch.Group = Group
for ranks in ([0], [0, 0], [0, 3]):
    try: Link.measure(ranks)
    except ValueError as e: print(e)
print(Link.measure([0, 1]), Link.measure([2, 0]), Link.measure())
"""


def test_every_process_gets_the_same_answer():
    pytest.importorskip("torch", reason="PyTorch is not installed")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": "3",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    start = [sys.executable, "-c", PROGRAM]
    all = [
        subprocess.Popen(start, env=env | {"RANK": str(k)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
        for k in range(3)
    ]
    try:
        said = [p.communicate(timeout=100) for p in all]
    finally:
        for p in all:
            p.kill()
    assert [p.returncode for p in all] == [0, 0, 0], said
    answers = {out for out, _ in said}
    assert len(answers) == 1
    one, twice, outside, links = answers.pop().splitlines()
    assert one.startswith("a link is between at least two ranks, not 1")
    assert twice.endswith("from 0 to 2, not `[0, 0]`") and outside.endswith("not `[0, 3]`")
    # as the slowest one of each group says it
    assert links == "Link(bw=0.5, latency=0.0002) Link(bw=0.333, latency=0.0003) Link(bw=0.533, latency=0.0003)"
