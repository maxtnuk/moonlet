# Compile for several devices from Python

A `Topology` says which devices there are, a `Placement` how a model is divided over them, and `compile` makes the plan. This is [`examples/two_chips.py`](../../crates/frontend/python/examples/two_chips.py):

```python
"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import build
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip").group("node", 2, "nvswitch", bw=900)
    print(compile(Placement(model, cluster, {"chip": "ffn"})).text, end="")
```

`mlp` is the function in [`mlp.py`](../../crates/frontend/python/examples/mlp.py), as in [Models in Python](../python.md). The two values mean what a [topology](../topologies.md) and a [placement](../placements.md) in a file mean: `print(cluster)` and `print(placement)` show those texts, and `save(path)` writes them.

- **Levels** go from the inside out: `Topology("chip").group("node", 2, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)`. `shape="ring"` joins the members without a switch.
- **A key** is what stands before the colon in [a line of a placement](../placements/lines.md), and the value what stands after it: `{"node,chip": "ffn"}`, `{"a -> chip": "h"}`. A line without a colon is cut after the arrow: `{"k ->": "whole"}`. Two lines for one level are a list: `{"chip": ["head", "ffn"]}`.
- **Without lines**, every device computes everything.
- **From a file:** `Placement(model, Path("a.topo.moonlet"), Path("a.place.moonlet"))`. A `str` is the text itself. A topology with memories or single links has to be such a text.

## Compare placements

A placement does not change. `p | {"chip": axis}` is a new one with another line for that key, and an empty list takes the lines of a key away. `p.on(cluster)` has the same lines on other devices. This is [`examples/placements.py`](../../crates/frontend/python/examples/placements.py):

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

`shape` says what a device has of an input before anything is compiled. If the layers are divided too, it is what a device has of one layer. To compare times, see [Find a fast placement in Python](estimate.md).

## Mistakes

A name that does not exist is found where the `Placement` is made. `Placement(model, cluster, {"chip": "fnn"})` raises `ModelError`:

```text
<placement>: there is no axis fnn in mlp
  | "chip": "fnn"
  |          ^^^
  help: did you mean ffn?
```

Whether every step of the model can read its pieces is found by `compile`, and [shown at the Python code](../models/mistakes.md).

## The result

`compile` gives a `System`, the same file that `moonlet compile` writes. It has the `text`, `save(path)`, `warnings` and `gathers`, which says what the compiler [gathers by itself](../placements/gathering.md) and how many bytes that is. `show("mlp.html")` writes [a page](../plan/page.md) for a browser, with what every device has and when it does what. To run it, see [Run a model for every token](run.md).

It is [compared with the model](../commands/compile.md#the-result-is-compared-with-the-model). If it computes something else, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves this out.
