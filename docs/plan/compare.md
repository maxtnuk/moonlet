# Compare placements

Two placements of one model differ in time, memory and communication. From Python, a program can try several. This is a whole file:

```python
"""The model of mlp.py on four chips: what each chip has of a weight, and what the chips send, for two placements."""

import re

from mlp import mlp

from moonlet.model import Model
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.view import show

if __name__ == "__main__":
    model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip").group("node", 2, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)
    p = Placement(model, cluster, {"node": "tok"})
    plans = {}
    for axis in ("ffn", "hidden"):
        q = p | {"chip": axis}
        plans[axis] = q.compile()
        sent = re.findall(r"(\w+:\w+: all_\w+ \S+)", plans[axis].text)
        print(f"chip: {axis}", q.shape("p.up"), *sent, sep="\n  ")
    show(plans, "both.html")
```

It prints:

<!-- run: python crates/frontend/python/examples/placements.py -->
```console
chip: ffn
  {hidden:4, ffn:16/chip}
  nvswitch:ar1: all_reduce mlp.p
  ib:ag1: all_gather mlp.s
chip: hidden
  {hidden:4/chip, ffn:16}
  nvswitch:ar1: all_reduce h_gate.p
  nvswitch:ar2: all_reduce h_up.p
  nvswitch:ag1: all_gather mlp.s
  ib:ag2: all_gather mlp.g1
```

`p | {"chip": axis}` is a [new placement with another line](../placements/lines.md#in-python). `shape` says what a device has of an input before anything is compiled; of layers that are divided, it is what a device has of one. The times are in [Find a fast placement in Python](../cost/estimate.md).

## On one page

`show` of `moonlet.view` gets the plans, each with a name of yours. The last line of the example wrote this page:

<!-- page: both.html at step 5 -->

- **step 2**: with *hidden*, `nvswitch:ar1` already adds up the parts of `h_gate`, and `nvswitch:ar2` those of `h_up`.
- **step 5**: with *ffn*, `nvswitch:ar1` is the first communication, and adds up `mlp`.

With the speeds of your devices, it also has [estimated times](times.md), and plans that are written already work too:

```text
show({"a": Plan.of(Path("a.system.moonlet")), "b": b}, "both.html", hardware=gpu)
```

- **A table** has the lines that only one placement has, how long each plan takes, how much of the time its devices compute and wait, what they send, and the most that one of them holds.
- **The times** have the same 0 and the same scale. A dotted line says how much sooner a plan is done.
- **What every device has** is shown at the same moment. `Play`, `Step` and the keys move all plans, and a click on a value marks those of the same name in the others.

The plans can be for several topologies. [`moonlet show --html`](../commands/show.md) makes such a page from files.

## What the devices wait for

This is on the page of a single plan too. It needs the estimate with overlap, because a measured start of a line also has the time of the program itself in it.

| Looks like | Means |
|---|---|
| a gap with stripes | the device computes nothing, although it still has something to compute |
| a frame around a communication, with stripes under a part of it | a device waited for that part; the rest was [hidden behind computing](../cost/overlap.md) |

Below the times is how long the devices wait, with the longest gaps. A click on one of them, or on a gap, says why: which line comes next, what it waits for, and what happened until then. That can be communication, or another device that computes first.

## What they send

Four cores are on two boards, and the link between the boards is slow. Each board takes half of `tok`, and each of its cores half of `ffn` ([a picture of two levels](../placements/levels.md)). As a file, the placement is:

<!-- run:
cp -r examples/small-mlp my-mlp && cd my-mlp
cat rack.place.moonlet
-->
```console
place mlp on G:
  board: tok
  core: ffn
```

`moonlet show` counts what this plan sends:

<!-- run:
moonlet compile . --topo rack --place rack 2>&1 | diff - <(printf '%s\n' '.: model mlp, topology rack, placement rack' 'output/rack.system.moonlet')
moonlet show output/rack.system.moonlet
-->
```console
output/rack.system.moonlet: 4 devices, all do the same

         devices 0-3
load     3 values, 320
compute  3: matmul ×2, silu
ar1      all_reduce mlp.s  tok:4(8) hidden:4, 64  among 0 1, 2 3
ag1      all_gather mlp  tok:8 hidden:4, gives 64, holds 128  among 0 2, 1 3
return   mlp

in all   bus ×1, gives 64, makes 64  cable ×1, gives 64, makes 128
held     448, at m1
```

All numbers are bytes. The `all_reduce` stays on a board. Only the `all_gather` uses the slow `cable`: a core gives its 64 bytes and then has 128, its own included. So 4 × 64 = 256 bytes go into the cables. The two cores of a board share its cable: `bw` is its speed in one direction, and not that of each core.

In an `all_reduce` between two devices, each sends its whole value once. With more, it depends on the algorithm, and [`moonlet-cost`](../cost.md) has the formulas.

Without the line `board: tok`, nothing crosses the cable. Three lines of the table are then:

<!-- run:
sed '/board: tok/d' rack.place.moonlet > cores.place.moonlet
moonlet compile . --topo rack --place cores 2>&1 | diff - <(printf '%s\n' '.: model mlp, topology rack, placement cores' 'output/cores.rack.system.moonlet')
moonlet show output/cores.rack.system.moonlet | grep -E 'load|in all|held'
-->
```console
load     3 values, 384
in all   bus ×1, gives 128, makes 128
held     640, at m1
```

**But fewer bytes can mean more work.** A level that no line names repeats it: now both boards compute all of `tok`. `moonlet show` does not count that. [`moonlet-cost --facts`](../../crates/compiler/cost/README.md) does: a core has 512 multiplications instead of 256.

If the next step can work with the halves, [keep the result divided](../placements/divided-results.md), and the last exchange is gone.

The plans of a page must read and return the same tensors: [the limits](../limits/page.md#several-plans).

Try it: `python crates/frontend/python/examples/placements.py`, [the whole file](../../crates/frontend/python/examples/placements.py)
