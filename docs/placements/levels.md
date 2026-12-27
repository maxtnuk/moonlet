# Divide over several levels

If the devices have several levels, each can divide an axis of its own. This divides the model of [Getting started](../getting-started.md) over four cores on two boards. The model stays as it is:

```python
"""The model of small_mlp.py on four cores: two boards with two cores each."""

from small_mlp import model

from moonlet.placement import Placement, compile
from moonlet.topology import Topology

cores = (
    Topology("core")
    .group("board", 2, "bus", bw=100)  # two cores make a board
    .group("rack", 2, "cable", bw=10)  # two boards make a rack
)
placement = Placement(model, cores, {"board": "tok", "core": "ffn"})

if __name__ == "__main__":
    compile(placement).show("four-cores.html")
```

Each board takes half of `tok`, and each core of a board half of `ffn`. An entry divides over the groups with its name, and not inside of one: with chips in nodes in a rack, `"node": "tok"` is over the nodes of the rack.

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ cp crates/frontend/python/examples/four_cores.py .
$ python four_cores.py
```

<!-- page: four-cores.html at step 5 -->

- **step 3**: the last product sums over an axis that is divided over the cores. So each core has a part of the sum `mlp`, for the tokens of its board: *shape 4 of 8 × 4*, *value 1 of 2 parts*.
- **step 4**: an `all_reduce` adds the two parts on each board, over the fast bus. Now the value is complete.
- **step 5**: an `all_gather` joins the halves of the boards, and the shape is whole. Only this uses the slow cable.

A level that you do not name divides nothing, and all of its members compute the same.

`{"board,core": "ffn"}` divides one axis over both levels: each of the four cores has a quarter. The plan then adds up in one step for each level, and a PyTorch program [may do it in one](../pytorch/other-exchanges.md#other-steps-than-in-the-plan).

## Two states at once

At first, `mlp` has two things missing: the rows of the other board, and the other core's part of every number. Each exchange repairs one: `bus:ar1` the numbers, and `cable:ag1` the rows. [What a chip can have of a value](../plan/states.md) shows each by itself.

## As many as you want

Each level of devices can have its entry in the placement. This is a larger model, with a `batch` and two layers, on 2, 4 and 8 chips:

![The same model on 2, 4 and 8 chips. First ffn is divided: the columns of wide are cut for the two chips of a node. Then batch is divided too: its rows are cut for the two nodes of a rack. Then each of two racks gets one of the two layers.](../images/levels-grow.svg)

[Eight chips on three levels](../examples/levels.md) has this in Python.

## Next

[Mistakes in a placement](mistakes.md) shows what you see if something is wrong. [Read a plan](../plan.md) goes on.
