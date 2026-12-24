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
    bytes_per_s={"softmax": 5e11, "load": 1e11},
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
            found[axis] = estimate(compile(p | {"chip": axis}), HARDWARE)
        except ModelError as e:
            refused[axis] = shorten(e.problems[0].message, 80)
    print("      all  without load")
    for axis, e in sorted(found.items(), key=lambda one: one[1].seconds):
        rest = sum(i.seconds for i in e.instructions if i.kind != "load")
        print(f"{e.seconds * 1e6:6.1f} µs     {rest * 1e6:6.1f} µs  chip: {axis}")
    for axis, why in refused.items():
        print(f"refused: chip: {axis} ({why})")
```

```console
$ python examples/fastest.py
      all  without load
 110.0 µs       26.1 µs  chip: head
 111.3 µs       74.6 µs  chip: hidden
 158.6 µs       27.5 µs  chip: tok
 186.2 µs       70.9 µs  chip: all
refused: chip: hd (attention: the placement does not fit flatten: hd is split, but head [...])
refused: chip: heads (there is no axis heads in attention)
```

`load` reads the inputs from outside, also the weights. If [they stay on the devices](run.md), only the first run does that, so the second column is the one to compare.

If all placements can be compiled, the fastest one is a line:

```python
best = min((p | {"chip": axis} for axis in ("tok", "head")), key=lambda q: estimate(compile(q), HARDWARE).seconds)
```

A placement that cannot be compiled raises `ModelError`, which the example notes and goes on.

## What the sum is

- **It is not the running time.** It adds up single instructions, and does not know what overlaps.
- **It can be wrong.** It was compared with measured times [only on one CPU](../cost/measured.md), never on a GPU or a real network. There, the order of two plans was wrong for 11 of 83 pairs.
- **An instruction without a time** makes `seconds` raise `ValueError`, which says what is missing. Otherwise the plan would look too fast. `known` is the sum of the others, and `unknown` has those without a time.
- **`instructions`** has all of them, each with `at`, `kind` and `seconds`.
- **An axis that is `UpTo`** counts with the most that it can be.

## The hardware

`Hardware` has the numbers of a [file with constants](../cost.md#the-constants), and `Hardware.of(Path("my.constants"))` reads one. `estimate` also takes the `Path`. Measure them on your hardware.

- **`latency`** needs each kind of link that the plan uses, by its name in the topology. Bandwidths are in the topology.
- **`bytes_per_s`** needs `load`. Give the speeds of `softmax`, `silu` and others that are more than multiplications too: without them only their memory counts, which is far too short.
