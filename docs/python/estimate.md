# Find a fast placement in Python

`estimate` says how long each instruction of a plan would take, by the formulas of [`moonlet-cost`](../cost.md). Nothing is run. This is [`examples/fastest.py`](../../crates/frontend/python/examples/fastest.py):

```python
"""Several placements of one attention layer in the order of their estimated times. Nothing is run."""

from textwrap import shorten

from moonlet.cost import Hardware, estimate
from moonlet.errors import ModelError
from moonlet.model import build
from moonlet.ops import dot, flatten, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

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
    model = build(attention, {"tok": 512, "hidden": 1024, "head": 8, "hd": 128, "all": 1024})
    p = Placement(model, Topology("chip", node=Level(4, "nvswitch", bw=900)))
    found, refused = {}, {}
    for axis in ("tok", "hidden", "head", "hd", "all", "heads"):
        try:
            # the weights stay on the chips, so only the first run loads them
            found[axis] = estimate(compile(p | {"chip": axis}), HARDWARE, loaded=True)
        except ModelError as e:
            refused[axis] = shorten(e.problems[0].message, 80)
    print("one by one  overlapped  hidden")
    for axis, e in sorted(found.items(), key=lambda one: one[1].seconds):
        print(f"{e.seconds * 1e6:7.1f} µs  {e.overlapped * 1e6:7.1f} µs  {e.hidden:6.0%}  chip: {axis}")
    for axis, why in refused.items():
        print(f"refused: chip: {axis} ({why})")
```

```console
$ python crates/frontend/python/examples/fastest.py
one by one  overlapped  hidden
   26.1 µs     26.1 µs      0%  chip: head
   27.5 µs     27.5 µs      0%  chip: tok
   70.9 µs     70.9 µs      0%  chip: all
   74.6 µs     72.7 µs     10%  chip: hidden
refused: chip: hd (attention: the placement does not fit flatten: hd is split, but head [...])
refused: chip: heads (there is no axis heads in attention)
```

If all placements can be compiled, the fastest one is a line:

```python
best = min((p | {"chip": axis} for axis in ("tok", "head")), key=lambda q: estimate(compile(q), HARDWARE).seconds)
```

A placement that cannot be compiled raises `ModelError`, which the example notes and goes on.

## What it says

- **`seconds`**: each device does one line after the other, as those of `start` do.
- **`overlapped`**: devices compute and communicate at the same time. Those of `start` do not. `hidden` is the part of the communication in which the device computes too, and `exposed` has the rest, with the reason. [How it is counted](../cost/overlap.md).
- **`instructions`** has the time of each line, as `at`, `kind` and `seconds`.
- **`spans(overlap=True)`** has when each line runs, as `at`, `devices`, `start` and `end`. With `overlap=False`, it is one line after the other. If layers are on different devices, or devices wait for different things, a line can have several spans.
- **An instruction without a time** makes all of the first ones raise `ValueError`, which says what is missing. Otherwise the plan would look too fast. `known` is the sum of the others, and `unknown` has those without a time.

**Nothing is measured.** The times were [compared with real ones](../cost/measured.md) on one GPU and one CPU, never on several real devices. With a few large pieces they were close, also if computing and communicating overlap. With many small ones they were up to 28 % too short.

## The hardware

`Hardware` has the numbers of a [file with constants](../cost.md#the-constants), and `Hardware.of(Path("my.constants"))` reads one. `estimate` also takes the `Path`. Measure them on your hardware.

- **`latency`** needs each kind of link that the plan uses, by its name in the topology. Bandwidths are in the topology.
- **`bytes_per_s`** needs `load`, if you leave out `loaded=True`. Give the speeds of `softmax`, `silu` and others that are more than multiplications too: without them only their memory counts, which is far too short.
