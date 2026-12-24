# Compare placements

Two placements of one model differ in time, memory and communication. From Python, a program can try several. This is [`examples/placements.py`](../../crates/frontend/python/examples/placements.py):

```python
"""The model of mlp.py on four chips: what each chip has of a weight, and what the chips send, for two placements."""

import re

from mlp import mlp

from moonlet.model import build
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip").group("node", 2, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)
    p = Placement(model, cluster, {"node": "tok"})
    for axis in ("ffn", "hidden"):
        q = p | {"chip": axis}
        sent = re.findall(r"(\w+:\w+: all_\w+ \S+)", compile(q).text)
        print(f"chip: {axis}", q.shape("p.up"), *sent, sep="\n  ")
```

```console
$ python crates/frontend/python/examples/placements.py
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

`p | {"chip": axis}` is a [new placement with another line](../placements/lines.md#in-python). `shape` says what a device has of an input before anything is compiled; of layers that are divided, it is what a device has of one. The times are in [Find a fast placement in Python](../python/estimate.md).

## On one page

`moonlet show --html` compiles a folder once for each `--place`:

```console
$ moonlet show examples/llama-mlp --topo two-chips --place one-chip --place two-chips --html both.html
examples/llama-mlp: model mlp, topology two-chips, placement one-chip
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
both.html: open it in a browser
```

<!-- page: both.html at step 6 -->

- **step 1**: `chip:m1` reads all of `gate` in the first plan, where both chips do all of the work. In the second one, each chip reads its half.
- **step 6**: `nvswitch:ar1` is what the second plan has to do for that.

With `--constants <file>`, it also has [estimated times](times.md). Plans that are written already work too:

```bash
moonlet show a.system.moonlet b.system.moonlet --html both.html --constants my.constants
```

- **A table** has the lines that only one placement has, how long each plan takes, how much of the time its devices compute and wait, what they send, and the most that one of them holds.
- **The times** have the same 0 and the same scale. A dotted line says how much sooner a plan is done.
- **What every device has** is shown at the same moment. `Play`, `Step` and the keys move all plans, and a click on a value marks those of the same name in the others.

Several `--topo` compare topologies. With as many `--place`, the first goes with the first.

## What the devices wait for

This is on the page of a single plan too. It needs the estimate with overlap, because a measured start of a line also has the time of the program itself in it.

| Looks like | Means |
|---|---|
| a gap with stripes | the device computes nothing, although it still has something to compute |
| a frame around a communication, with stripes under a part of it | a device waited for that part; the rest was [hidden behind computing](../cost/overlap.md) |

Below the times is how long the devices wait, with the longest gaps. A click on one of them, or on a gap, says why: which line comes next, what it waits for, and what happened until then. That can be communication, or another device that computes first.

## What they send

Four cores are on two boards, and the link between the boards is slow. Each board takes half of `tok`, and each of its cores half of `ffn` ([a picture of two levels](../placements/levels.md)):

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ cat rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile . --topo rack --place rack
.: model mlp, topology rack, placement rack
output/rack.system.moonlet
$ moonlet show output/rack.system.moonlet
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

Without the line `board: tok`, nothing crosses the cable:

```console
$ sed '/board: tok/d' rack.place.moonlet > cores.place.moonlet
$ moonlet compile . --topo rack --place cores
.: model mlp, topology rack, placement cores
output/cores.rack.system.moonlet
$ moonlet show output/cores.rack.system.moonlet | grep -E 'load|in all|held'
load     3 values, 384
in all   bus ×1, gives 128, makes 128
held     640, at m1
```

**But fewer bytes can mean more work.** A level that no line names repeats it: now both boards compute all of `tok`. `moonlet show` does not count that. [`moonlet-cost --facts`](../../crates/compiler/cost/README.md) does: a core has 512 multiplications instead of 256.

If the next step can work with the halves, [keep the result divided](../placements/divided-results.md), and the last exchange is gone.

## Limits

- All plans of a page must read the same tensors and return the same, with the same sizes. Whether they compute the same, [`moonlet same`](../commands/same.md) tells.
- Values are matched by their names, and nothing else.
- `--times` is for a page with one plan.
