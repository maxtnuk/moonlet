# Find a fast placement in Python

`estimate` says how long each instruction of a plan would take, by the formulas of [`moonlet-cost`](../cost.md). This is a whole file:

```python
"""Several placements of one attention layer in the order of their estimated times. Nothing is run."""

from textwrap import shorten

from moonlet.cost import Hardware, estimate
from moonlet.errors import ModelError
from moonlet.model import Model
from moonlet.ops import dot, flatten, rename, softmax
from moonlet.placement import Placement
from moonlet.topology import Topology

# made-up numbers: measure those of your hardware
HARDWARE = Hardware(
    muls_per_s=1e14,
    memory_bytes_per_s=2e12,
    latency={"nvswitch": 1e-6},
    bytes_per_s={"softmax": 5e11},
)


def attention[tok, hidden, head, hd, all, t](
    x: {tok, hidden}, q: {hidden, head, hd}, v: {hidden, head, hd}, o: {all, hidden}
) -> {tok, hidden}:
    queries = dot(x, q, over=hidden)
    seen = rename(dot(x, v, over=hidden), tok, to=t)
    y = dot(softmax(dot(queries, seen, over=hd), over=t), seen, over=t)
    return dot(flatten(y, (head, hd), to=all), o, over=all)


if __name__ == "__main__":
    model = Model(attention, {"tok": 512, "hidden": 1024, "head": 8, "hd": 128, "all": 1024})
    p = Placement(model, Topology("chip").group("node", 4, "nvswitch", bw=900))
    found, refused = {}, {}
    for axis in ("tok", "hidden", "head", "hd", "all", "heads"):
        try:
            q = p | {"chip": axis}
            # the weights stay on the chips, so only the first run loads them
            found[axis] = estimate(q.compile(), HARDWARE, loaded=True)
        except ModelError as e:
            refused[axis] = shorten(e.problems[0].message, 80)
    print("one by one  overlapped  hidden")
    for axis, e in sorted(found.items(), key=lambda one: one[1].seconds):
        print(f"{e.seconds * 1e6:7.1f} µs  {e.overlapped * 1e6:7.1f} µs  {e.hidden:6.0%}  chip: {axis}")
    for axis, why in refused.items():
        print(f"refused: chip: {axis} ({why})")
```

It prints:

<!-- run: python crates/frontend/python/examples/fastest.py -->
```console
one by one  overlapped  hidden
   28.2 µs     28.2 µs      0%  chip: head
   29.6 µs     29.6 µs      0%  chip: tok
   79.3 µs     79.3 µs      0%  chip: all
   83.0 µs     81.1 µs     10%  chip: hidden
refused: chip: hd (the placement does not fit `flatten`: `hd` is split, but `head` before it [...])
refused: chip: heads (there is no axis `heads` in `attention`)
```

If all placements can be compiled, the fastest one is a line:

```python
best = min((p | {"chip": axis} for axis in ("tok", "head")), key=lambda q: estimate(q.compile(), HARDWARE).seconds)
```

A placement that cannot be compiled raises `ModelError`, which the example notes and goes on.

## What it says

- **`seconds`**: each device does one line after the other, as those of `start` do.
- **`overlapped`**: devices compute and communicate at the same time. Those of `start` do not. `hidden` is the part of the communication in which the device computes too, and `exposed` has the rest, with the reason. [How it is counted](overlap.md).
- **`instructions`** has the time of each line, as `at`, `kind` and `seconds`.
- **`spans(overlap=True)`** has when each line runs, as `at`, `devices`, `start` and `end`. With `overlap=False`, it is one line after the other. If layers are on different devices, or devices wait for different things, a line can have several spans.
- **An instruction without a time** makes all of the first ones raise `ValueError`, which says what is missing. Otherwise the plan would look too fast. `known` is the sum of the others, and `unknown` has those without a time.

**Nothing is measured.** For 3,140 small plans, the times were [compared with those of two real GPUs](../benchmarks/estimates.md): 80 % of the plans took between 0.87 and 1.25 times as long as estimated. The fastest placement was found more reliably than its time.

## The hardware

`Hardware` has the numbers of a [file with constants](../cost.md#the-constants), and `Hardware.of(Path("my.constants"))` reads one. `estimate` also takes the `Path`. Measure them on your hardware: [for a GPU](#measure-a-gpu), a function does it.

- **`latency`** needs each kind of link that the plan uses, by its name in the topology. Bandwidths are in the topology.
- **`memories`** needs each [other memory](../plan/memory-times.md) of the plan: `{"sram": 2e13}`.
- **`bytes_per_s`** needs `load`, if you leave out `loaded=True`. Give a speed also for what is more than multiplications, or only its memory counts, which is far too short: `softmax`, `silu`, `rmsnorm`, `div`, `reciprocal`, `sqrt`, `exp`, `log`, `erf`, `cos` and `sin`.

## The times on a page

With `hardware=`, the page of a plan has these times:

```python
"""A page with the estimated times of a plan. Nothing is run."""

from moonlet.cost import Hardware
from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology

# of an RTX 4060 Ti: Hardware.measure() finds out those of your GPU
GPU = Hardware(muls_per_s=6.01e12, memory_bytes_per_s=2.48e11, start=1.7e-6, latency={"pcie": 2.5e-6})


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


if __name__ == "__main__":
    model = Model(mlp, {"tok": 1024, "hidden": 1024, "ffn": 4096})
    chips = Topology("chip").group("node", 2, "pcie", bw=13.3)
    plan = Placement(model, chips, {"chip": "ffn"}).compile()
    plan.show("times.html", hardware=GPU)
```

The page:

<!-- run:
cp crates/frontend/python/examples/times.py .
python times.py
-->

<!-- page: times.html at 0.2 ms -->

- **0.2 ms**: `chip:m1` multiplies on both chips, and nothing is on its way.
- **0.95 ms**: `pcie:ar1` is on its way, and the chips have nothing left to compute.

The page says where the speeds are from: from which GPU, if `Hardware.measure` found them, and else that they were given in Python.

## Measure a GPU

```python
from dataclasses import replace

from moonlet.cost import Hardware

gpu = Hardware.measure("cuda", dtype="f32")
gpu = replace(gpu, latency={"pcie": 2.6e-5})  # one GPU says nothing about links: Link.measure() does
gpu.save("my.constants")  # with overwrite=True, if there is an older file
```

This takes about ten seconds and needs PyTorch. It computes only with random numbers. `estimate(plan, gpu)` takes the result, and `Hardware.of("my.constants")` reads it again. The file says at its top which GPU it was, with which PyTorch, and when.

- **`dtype`** is `f32`, `bf16`, `f16` or `f64`. A GPU can multiply in `bf16` four times as fast as in `f32`, but `Hardware` has one speed. For a plan with both, the products of the other type are wrong by that factor, so take the type in which most is multiplied.
- **What is measured:** a large `matmul`, a large `add`, each operation in the list above, for `step` a `softmax` that is not along the last axis, and for `start` the shortest operations. Each number is the median of several.
- **What is not:** links, for which there is [`Link.measure`](link.md), and `load`, so use `loaded=True`. A plan that needs one of them says which.
- **Too little free memory** makes the values smaller. If they would fit into the caches of the GPU, it stops and says so.

Try it: `python crates/frontend/python/examples/fastest.py`, [the whole file](../../crates/frontend/python/examples/fastest.py)
