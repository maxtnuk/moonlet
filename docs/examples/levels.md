# Eight chips on three levels

Chips are in a node, nodes in a rack, racks in a cluster. The model has two layers, and says nothing about that:

```python
"""A model with two layers on eight chips: two in a node, two nodes in a rack, two racks."""

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params, Stack


class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[layer, hidden, ffn](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[batch, tok, hidden, ffn](x: {batch, tok, hidden}, p: Mlp[hidden, ffn]):
    wide = silu(dot(x, p.up, over=hidden))
    return x + dot(wide, p.down, over=ffn)


def net[batch, tok, layer, hidden, ffn](x: {batch, tok, hidden}, p: Net[layer, hidden, ffn]):
    for q in p.layers:
        x = mlp(x, q)
    return x


model = build(net, {"batch": 4, "tok": 8, "layer": 2, "hidden": 4, "ffn": 16})
chips = (
    Topology("chip")
    .group("node", 2, "nvswitch", bw=900)  # two chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .group("cluster", 2, "ethernet", bw=12.5)  # two racks
)
placement = Placement(model, chips, {"rack": "layer", "node": "batch", "chip": "ffn"})

if __name__ == "__main__":
    compile(placement).show("eight-chips.html")
```

`Mlp` has the weights of a layer, and `Stack` is one such group [for each layer](../models/layers.md). In the placement, `"rack": "layer"` gives each rack of the cluster its own layers.

## What the chips send

```console
$ cp crates/frontend/python/examples/eight_chips.py .
$ python eight_chips.py
```

<!-- page: eight-chips.html at step 6 -->
![Rack 0 computes layer 0. In each node, nvswitch adds the two parts of a sum. Then each chip sends its piece over ethernet to the chip in the same place of rack 1, which computes layer 1 in the same way. At the end, ib joins the two halves of the batch.](../images/levels-flow.svg)

- **step 4**: an `all_reduce` adds inside each node of rack 0. Rack 1 waits.
- **step 6**: a `send` crosses the outermost level, from rack to rack, over ethernet.
- **step 10**: the same `all_reduce` as in step 4, now in rack 1.
- **step 12**: an `all_gather` joins the two halves of the batch, between the nodes of rack 1.

## Another placement

It needs no other model. Here all eight chips do the same, and nothing is sent between the layers:

```console
$ sed 's/"rack": "layer", "node": "batch"/"rack": "batch", "node": "tok"/; s/eight-chips.html/same-work.html/' eight_chips.py > same_work.py
$ python same_work.py
```

<!-- page: same-work.html at step 8 -->

- **step 4** and **step 9**: an `all_reduce` for each layer, inside the nodes.
- **step 11**: an `all_gather` joins the tokens, over ib.
- **step 12**: another `all_gather` joins the halves of the batch, over ethernet.

It has twice as many weights on every chip, and no chip waits for another rack.
