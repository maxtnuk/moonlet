"""Devices that stay, each a process of its own."""

import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from array import array
from pathlib import Path

import decode
import pytest

from moonlet.dtypes import bf16, f16, f64, i32, i64
from moonlet.model import Model, Plan, UpTo
from moonlet.ops import convert, dot, erf, silu, softmax, take
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.weights import Params, Stack

ROOT = Path(__file__).parents[1]
ONE = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n"
SIZES = {"tok": UpTo(5), "head": 4, "h": 3, "ctx": 8}


def compiled(devices: int) -> Plan:
    lines = decode.LINES if devices > 1 else {}
    return Placement(Model(decode.decode, SIZES), Topology("chip").group("node", devices, "nvswitch", bw=900), lines).compile()


def numbers(*shape: int, seed: int):
    r = random.Random(seed)
    make = lambda s: [make(s[1:]) for _ in range(s[0])] if s else r.randrange(-8, 9) / 8
    return make(shape)


X, W = numbers(5, 3, seed=1), numbers(4, 3, seed=2)
EMPTY = [[[0] * 3] * 4] * 8


def at_once() -> list:
    """What decode computes for all tokens, without moonlet."""
    k = [[[a * b for a, b in zip(x, w)] for w in W] for x in X]
    out = []
    for t, x in enumerate(X):
        out.append([])
        for head in range(4):
            seen = [k[s][head] for s in range(t + 1)]
            weights = [math.exp(sum(a * b for a, b in zip(x, row))) for row in seen]
            out[-1].append([sum(p * row[h] for p, row in zip(weights, seen)) / sum(weights) for h in range(3)])
    return out


def alive(process: int) -> bool:
    try:
        return Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError, ProcessLookupError:  # the second if it ends between opening and reading
        return False


def until_busy(process: int) -> None:
    """Waits until the process has computed for a second."""
    start = time.monotonic()
    while sum(map(int, Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()[11:13])) < 100:
        assert time.monotonic() - start < 60, "the device does not compute"
        time.sleep(0.01)


linux = pytest.mark.skipif(sys.platform != "linux", reason="looks into /proc")


# ---------------- values ----------------


# 3 devices cannot divide the 4 heads equally, so the cache has padding
@pytest.mark.parametrize("devices", [1, 2, 3, 4])
@pytest.mark.parametrize("runs", [[1, 1, 1, 1, 1], [3, 1, 1], [5]])
def test_token_by_token_is_the_same_as_all_at_once(devices, runs):
    found, first = [], 0
    with compiled(devices).start(w=W, cache=EMPTY) as p:
        assert (p.inputs, p.returns, len(p.processes)) == (("cache", "slot", "w", "x"), ("y",), devices)
        assert p.read("cache").tolist() == EMPTY
        for n in runs:
            y = p.run({"x": X[first : first + n]}, slot=[*range(first, first + n)])
            assert y.shape == (n, 4, 3)
            found += y.tolist()
            first += n
        cache = p.read("cache").tolist()
    assert cache == [[[a * b for a, b in zip(x, w)] for w in W] for x in X] + EMPTY[5:]
    far = max(abs(a - b) for t, u in zip(found, at_once(), strict=True) for h, i in zip(t, u) for a, b in zip(h, i))
    assert far < 1e-6


def both_ways[tok, h](x: {tok, h}):
    a = softmax(x, over=h)
    return softmax(a, over=tok)


# 3 devices cannot divide the 4 entries of h equally, so there is padding
@pytest.mark.parametrize("devices", [2, 3, 4])
def test_a_value_that_is_divided_again(devices):
    m, topology = Model(both_ways, {"tok": 5, "h": 4}), Topology("chip").group("node", devices, "nvswitch", bw=900)
    plan = Placement(m, topology, {"chip": "tok", "a -> chip": "h"}).compile()
    assert "all_to_all a" in plan.text and not plan.gathers
    x = numbers(5, 4, seed=3)
    a = [[math.exp(c) / sum(map(math.exp, row)) for c in row] for row in x]
    right = [[math.exp(row[h]) / sum(math.exp(r[h]) for r in a) for h in range(4)] for row in a]
    with plan.start() as p:
        got = p.run(x=x).tolist()
    assert max(abs(b - c) for row, own in zip(got, right, strict=True) for b, c in zip(row, own, strict=True)) < 1e-6


def two[a](x: {a} @ bf16, y: {a} @ f16, z: {a} @ i32):
    a64 = convert(x, to=f64)
    b16 = convert(y, to=bf16)
    c16 = convert(x, to=f16)
    d64 = convert(z, to=i64)
    e32 = convert(d64, to=i32)
    return a64, b16, c16, d64, e32


def test_element_types():
    with Placement(Model(two, {"a": 2}), ONE).compile().start() as p:
        x, y, z = array("f", [1.5, -2]), memoryview(array("f", [0.5, 3])), memoryview(array("q", [7, -(2**31)]))
        out = p.run(x=x, y=y, z=z)
        # z with 4 bytes for each cell, and with 8 above
        again = p.run(x=x, y=y, z=array("i", [7, -(2**31)]))
    assert [r.format for r in out] == ["d", "f", "e", "q", "i"]
    assert [r.tolist() for r in out[:2]] == [[1.5, -2], [0.5, 3]]
    assert bytes(out[2]) == b"\x00\x3e\x00\xc0"
    assert [r.tolist() for r in out[3:]] == [[7, -(2**31)]] * 2
    assert [bytes(r) for r in again] == [bytes(r) for r in out]
    assert not out[0].readonly


def named[a](k: {a}, q: {a}):
    new = k + q
    both = k * q
    return new, both


def turned[tok, hidden, new](x: {tok, hidden}, back: {new} @ i32):
    return take(x, 7 - back, over=tok)


def test_ids_that_begin_with_a_number():
    system = Placement(Model(turned, {"tok": 8, "hidden": 1, "new": 8}), ONE).compile()
    with system.start() as p:
        assert p.run(x=[[t] for t in range(8)], back=[*range(8)]).tolist() == [[t] for t in range(7, -1, -1)]


def test_carry_with_other_names():
    system = Placement(Model(named, {"a": 1}), ONE).compile()
    with system.start(k=[1], carry={"new": "k"}) as p:
        assert [p.run(q=[q]).tolist() for q in (1, 2, 3)] == [[1], [4], [12]]
        assert p.read("k").tolist() == [7]
    with system.start(k=[1]) as p:
        assert [[x.tolist() for x in p.run(q=[q])] for q in (1, 2)] == [[[2], [1]], [[3], [2]]]


@pytest.fixture(scope="module")
def f32_memory() -> Path:
    """The program of the example `f32-memory`, a device with a memory of its own."""
    if not shutil.which("cargo"):
        pytest.skip("cargo is not installed")
    manifest = ROOT.parents[2] / "examples/f32-memory/Cargo.toml"
    build = ["cargo", "build", "--locked", "--bin", "f32-memory", "--message-format", "json", "--manifest-path", str(manifest)]
    said = subprocess.run(build, stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
    (file,) = [file for line in said.splitlines() if (file := json.loads(line).get("executable"))]
    return Path(file)


def test_another_program_for_a_kind(f32_memory):
    for program in (f32_memory, str(f32_memory)):
        with Placement(Model(named, {"a": 2}), ONE).compile().start(k=[1, 2], carry={"new": "k"}, device_programs={"chip": program}) as p:
            if sys.platform == "linux":
                assert [Path(f"/proc/{n}/exe").readlink() for n in p.processes] == [f32_memory.resolve()]
            assert [p.run(q=[q, 0.5]).tolist() for q in (1, 2, 3)] == [[1, 1], [4, 1.25], [12, 1.5]]
            assert p.read("k").tolist() == [7, 3.5]


def test_the_other_program_says_what_it_cannot_do(f32_memory):
    system = Placement(Model(silu_of_f64, {"a": 1}), ONE).compile()
    with system.start() as p:
        assert p.run(x=[0]).tolist() == [0]
    with pytest.raises(
        RuntimeError, match="^device 0: 2 instructions cannot run on .*\n.*: the memory of this device has only `f32`, not `f64`"
    ):
        system.start(device_programs={"chip": f32_memory})


def silu_of_f64[a](x: {a} @ f64):
    return silu(x)


def takes_the_names_of_arguments[a](timeout: {a}, device_programs: {a}):
    return timeout + device_programs


def test_inputs_with_the_names_of_arguments():
    system = Placement(Model(takes_the_names_of_arguments, {"a": 1}), ONE).compile()
    with system.start({"device_programs": [1], "timeout": [2]}, timeout=60, device_programs={}) as p:
        assert p.run().tolist() == [3]


def test_arrays_of_numpy():
    np = pytest.importorskip("numpy")
    with compiled(2).start(w=np.array(W, "f4"), cache=np.zeros((8, 4, 3), "f4")) as p:
        # an array that is not in one piece
        x = np.asfortranarray(np.array(X, "f4"))
        y = np.asarray(p.run(x=x, slot=np.arange(5)))
    assert y.dtype == np.float32 and y.flags.writeable
    assert np.abs(y - at_once()).max() < 1e-6


def erf_and_gelu[t, h](x: {t, h} @ f64, y: {t, h}):
    exact = erf(x)
    gelu = y * (erf(y * 0.7071067811865476) + 1) * 0.5
    return exact, gelu


@pytest.mark.parametrize("devices", [1, 2])
def test_erf_and_the_exact_gelu(devices):
    np, torch = pytest.importorskip("numpy"), pytest.importorskip("torch")
    # 0, tiny numbers, both sides of where `moonlet_runtime::erf` goes on in another way, and where the next number is 1
    edges = [0.0, 5e-324, 1e-300, 1e-9, 1.4999999999999998, 1.5, 1.5000000000000002, 5.9, 6.0, 7.0, 1e300, math.inf]
    x = np.concatenate([edges, np.negative(edges), np.random.default_rng(0).uniform(-6, 6, 4072)]).reshape(16, 256)
    # below -5, the 1 in the formula takes the digits of the result, in the function of PyTorch too
    y = np.random.default_rng(1).uniform(-5, 12, x.shape).astype("f4")
    topology = Topology("chip").group("node", devices, "nvswitch", bw=900)
    with Placement(Model(erf_and_gelu, {"t": 16, "h": 256}), topology, {"chip": "h"} if devices > 1 else {}).compile().start() as p:
        exact, gelu = map(np.asarray, p.run(x=x, y=y))
    want = np.vectorize(math.erf)(x)
    assert (np.abs(exact - want) <= 5 * np.spacing(np.abs(want))).all()
    assert (np.signbit(exact) == np.signbit(x)).all() and np.abs(exact).max() == 1
    assert np.abs(gelu - torch.nn.functional.gelu(torch.from_numpy(y)).numpy()).max() < 2e-6


def over_values[t, h](x: {t, h}, y: {t, h} @ f64):
    one = 1 / x
    two = 2 / x
    zero = 0 / x
    minus = -0.3 / y
    return one, two, zero, minus


@pytest.mark.parametrize("devices", [1, 2])
def test_a_number_over_a_value(devices):
    """The bits of PyTorch, which multiplies by the reciprocal: 49 times 1 / 49 is not 1."""
    np, torch = pytest.importorskip("numpy"), pytest.importorskip("torch")
    edges = [0.0, 1e-45, 1e-39, 1.0, 3.0, 49.0, 1.7e38, 3.4e38, math.inf, math.nan]
    y = np.concatenate([edges, np.negative(edges), np.random.default_rng(0).normal(size=4076) * 9]).reshape(16, 256)
    x = y.astype("f4")
    topology = Topology("chip").group("node", devices, "nvswitch", bw=900)
    with Placement(Model(over_values, {"t": 16, "h": 256}), topology, {"chip": "h"} if devices > 1 else {}).compile().start() as p:
        ours = [np.asarray(a) for a in p.run(x=x, y=y)]
    a, b = torch.from_numpy(x), torch.from_numpy(y)
    for mine, theirs in zip(ours, [1 / a, 2 / a, 0 / a, -0.3 / b], strict=True):
        theirs = theirs.numpy()
        real = ~np.isnan(theirs)
        assert (np.isnan(mine) == ~real).all() and mine[real].tobytes() == theirs[real].tobytes()


# ---------------- the names of the model ----------------

ROWS = [[1, 2], [3, 4]]


class Scale[h](Params):
    k: {h}


class Scales[layer, h](Params):
    layers: Stack[layer, Scale[h]]


def scaled[t, h](x: {t, h}, p: Scale[h]) -> {t, h}:
    return x * p.k


def every[t, h, layer](x: {t, h}, p: Scales[layer, h]):
    for q in p.layers:
        x = scaled(x, q)
    return x


def last[t, h, layer](x: {t, h}, p: Scales[layer, h]):
    return scaled(x, p.layers[1])


def alike[t, h](x: {t, h}, p: Scale[h], p_k: {h}) -> {t, h}:
    return x * p.k + p_k


def plan_of(model, **more: int) -> Plan:
    return Placement(Model(model, {"t": 2, "h": 2} | more), Topology("chip").group("node", 2, "nvswitch"), {"chip": "h"}).compile()


@pytest.mark.parametrize("name", ["p.k", "p_k"])
def test_an_input_has_the_name_of_the_model_or_of_the_plan(name):
    with plan_of(scaled).start({name: [2, 3]}) as p:
        assert p.run(x=ROWS).tolist() == [[2, 6], [6, 12]]
        assert p.inputs == ("p.k", "x")
        assert p.read("p.k").tolist() == p.read("p_k").tolist() == [2, 3]
        with pytest.raises(ValueError, match=r"^`p\.k` was given at the start"):
            p.run({"p_k": [2, 3]}, x=ROWS)


def test_a_weight_that_several_groups_have():
    def both[t, h](x: {t, h}, p: Scale[h], q: Scale[h]) -> {t, h}:
        return x * p.k * q.k

    with pytest.raises(ValueError, match=r"\n  help: write one of `p_k=…`, `q_k=…`, since `k` is in several groups of weights$"):
        plan_of(both).start(k=[2, 3])


def test_a_weight_and_an_input_that_the_plan_would_call_the_same():
    # the plan has p_k for p.k, and p_k_2 for p_k
    with plan_of(alike).start({"p.k": [2, 3], "p_k": [10, 20]}) as p:
        assert p.run(x=ROWS).tolist() == [[12, 26], [16, 32]]
        assert p.inputs == ("p.k", "p_k", "x")


@pytest.mark.parametrize("dot", ["p.layers.k", "p_layers_k"])
def test_a_weight_of_a_layer(dot):
    with plan_of(every, layer=2).start({f"{dot}@0": [2, 3], f"{dot}@1": [1, 10]}) as p:
        assert p.run(x=ROWS).tolist() == [[2, 60], [6, 120]]
        assert p.inputs == ("p.layers.k@0", "p.layers.k@1", "x")
    with plan_of(last, layer=2).start({f"{dot}@1": [2, 3]}) as p:
        assert p.run(x=ROWS).tolist() == [[2, 6], [6, 12]]


@pytest.mark.parametrize(
    "given, kind, says",
    [
        ({"p.kk": [2, 3]}, ValueError, "there is no input `p.kk`. The inputs are `p.k`, `x`\n  help: did you mean `p.k`?"),
        (
            {"k": [2, 3]},
            ValueError,
            "there is no input `k`. The inputs are `p.k`, `x`\n  help: `k` is called `p.k` here, since it is in a group of weights: write `p_k=…`",
        ),
        (
            {"p.k": [2, 3, 4]},
            ValueError,
            "`p.k` has the size 3 along `h` instead of 2\n  given    [3]\n            ^\n  needed   {h:2}\n            ^^^",
        ),
        (
            {"p.k": [0.1, 3]},
            ValueError,
            '`p.k` is `float64`, and `float32` in the plan. The cell [0] is 0.1, which would be rounded\n  help: give `np.asarray(k, "float32")`, which rounds it. ',
        ),
        ({"p.k": [2, 3], "p_k": [2, 3]}, TypeError, "given twice: `p.k` and `p_k` are the same input"),
    ],
)
def test_a_mistake_has_the_name_of_the_model(given, kind, says):
    with pytest.raises(kind, match="^" + re.escape(says)):
        plan_of(scaled).start(given)


# ---------------- mistakes ----------------


@pytest.mark.parametrize(
    "first, options, says",
    [
        (
            {"w": W, "cahce": EMPTY},
            {},
            "there is no input `cahce`. The inputs are `cache`, `slot`, `w`, `x`\n  help: did you mean `cache`?",
        ),
        ({"w": W}, {}, "`cache.new` is the next `cache`, but the first run needs `cache` too"),
        ({"w": W[:3], "cache": EMPTY}, {}, r"`w` has the size 3 along `head` instead of 4\n  given    \[3, 3\]\n"),
        ({"w": W, "cache": EMPTY}, {"carry": {"cache.old": "cache"}}, "there is no result `cache.old`. The results are `y`, `cache.new`"),
        ({"w": W, "cache": EMPTY}, {"timeout": -1}, "timeout: "),
        ({"w": W, "cache": EMPTY}, {"device_programs": {"chip": "x", "gpu": "y"}}, "^no device of this run is a `gpu`$"),
    ],
)
def test_a_wrong_start(first, options, says):
    with pytest.raises(ValueError, match=says):
        compiled(2).start(first, **options)


def test_a_program_that_is_not_there():
    with pytest.raises(RuntimeError, match=r"^cannot start device 0 \(/no/such/file\): "):
        compiled(2).start(w=W, cache=EMPTY, device_programs={"chip": "/no/such/file"})


class Strange:
    pass


def test_after_a_wrong_input_the_devices_go_on():
    with compiled(2).start(w=W, cache=EMPTY) as p:
        for given, kind, says in [
            ({}, ValueError, "these inputs are missing: `slot`, `x`"),
            ({"x": X[:1], "slot": [0], "w": W}, ValueError, "`w` was given at the start, and stays on the devices"),
            ({"x": X[:1], "slot": [0.5]}, ValueError, "`slot`: .*which `i32` cannot hold$"),
            (
                {"x": [[0.1] * 3], "slot": [0]},
                ValueError,
                r"^`x` is `float64`, and `float32` in the plan. The cell \[0, 0\] is 0.1, which would be rounded\n  help: give `np.asarray\(x, \"float32\"\)`.*`float64` in Python",
            ),
            (
                {"x": memoryview(array("q", [1, 2, 2**24 + 1])).cast("B").cast("q", (1, 3)), "slot": [0]},
                ValueError,
                r"^`x` is `int64`, and `float32` in the plan. The cell \[0, 2\] is 16777217.0, which would be rounded\n.*by itself$",
            ),
            ({"x": [[1e39] * 3], "slot": [0]}, ValueError, "`x`: .*1e39, which `f32` cannot hold$"),
            ({"x": [[1, 2], [3]], "slot": [0]}, ValueError, "`x`: lists that stand side by side"),
            ({"x": X[:1], "slot": [2**53 + 1]}, ValueError, "`slot`: 9007199254740993 is too large"),
            ({"x": Strange(), "slot": [0]}, TypeError, "`x` is a `Strange`, and not an array"),
            ({"x": X[:1], "slot": array("H", [0])}, TypeError, "`slot` has cells of the format `'H'`"),
        ]:
            with pytest.raises(kind, match=says):
                p.run(given)
        with pytest.raises(TypeError, match="given twice: `x`"):
            p.run({"x": X[:1]}, x=X[:1])
        with pytest.raises(ValueError, match="`x` does not stay on the devices"):
            p.read("x")
        assert p.run(x=X[:1], slot=[0]).shape == (1, 4, 3)


# ---------------- the end ----------------


@linux
def test_a_run_that_fails():
    p = compiled(2).start(w=W, cache=EMPTY)
    with pytest.raises(
        RuntimeError,
        match=r"device \d: chip:\w+: .* is 8, but the table or cache whose entry it names has only the entries 0 to 7\n  help: make that axis larger",
    ) as e:
        p.run(x=X[:1], slot=[8])
    assert not any(map(alive, p.processes))
    with pytest.raises(RuntimeError) as again:
        p.run(x=X[:1], slot=[0])
    assert str(again.value) == f"the devices were stopped: {e.value}"


@linux
def test_close():
    with compiled(2).start(w=W, cache=EMPTY) as p:
        assert all(map(alive, p.processes))
    assert not any(map(alive, p.processes))
    p.close()
    with pytest.raises(RuntimeError, match="the devices have ended, because close was called"):
        p.read("cache")
    # without `with`, they end when nothing refers to them any more
    q = compiled(2).start(w=W, cache=EMPTY)
    processes = q.processes
    del q
    assert not any(map(alive, processes))


def long[a, b, c](x: {a, b}, w: {b, c}):
    return silu(dot(x, w, over=b))


def long_run():
    n = 3000
    zeros = memoryview(bytearray(4 * n * n)).cast("f", (n, n))
    return Placement(Model(long, {"a": n, "b": n, "c": n}), ONE).compile().start(w=zeros), zeros


@linux
def test_close_while_another_thread_waits():
    p, x = long_run()
    said = []

    def run():
        try:
            p.run(x=x)
        except RuntimeError as e:
            said.append(str(e))

    t = threading.Thread(target=run)
    t.start()
    # `run` does not stop the other threads of Python, such as this one
    until_busy(p.processes[0])
    start = time.monotonic()
    p.close()
    t.join()
    assert time.monotonic() - start < 2 and said == ["the devices were stopped on request, and what they kept is lost"]
    assert not any(map(alive, p.processes))


CALLER = """
import signal, sys
# a shell makes what it runs in the background ignore Ctrl-C
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.path.insert(0, "tests")
from test_running import alive, long_run
p, x = long_run()
print(*p.processes, flush=True)
try:
    p.run(x=x)
except KeyboardInterrupt:
    print("interrupted", any(map(alive, p.processes)), flush=True)
"""


@linux
@pytest.mark.parametrize("how, says", [(signal.SIGINT, "interrupted False\n"), (signal.SIGKILL, "")])
def test_the_caller_is_stopped(how, says):
    path = os.pathsep.join([str(ROOT / "examples"), *sys.path])
    caller = subprocess.Popen(
        [sys.executable, "-c", CALLER], cwd=ROOT, env=os.environ | {"PYTHONPATH": path}, stdout=subprocess.PIPE, text=True
    )
    processes = [int(p) for p in caller.stdout.readline().split()]
    (device,) = processes
    until_busy(device)
    start = time.monotonic()
    caller.send_signal(how)
    assert caller.stdout.read() == says
    caller.wait()
    while any(map(alive, processes)):
        assert time.monotonic() - start < 10, "devices are left"
        time.sleep(0.01)
    assert time.monotonic() - start < 10


def test_the_example():
    r = subprocess.run([sys.executable, "examples/decode.py"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    first, second, third, cache = r.stdout.splitlines()
    assert first == "0 [[1.0, 0.0], [3.0, 0.0]]"
    assert cache == "[[[1.0, 0.0], [3.0, 0.0]], [[0.0, 2.0], [0.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]]"
