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

Each board takes half of `tok`, and each core of a board half of `ffn`.

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ cp crates/frontend/python/examples/four_cores.py .
$ python four_cores.py
```

<!-- page: four-cores.html at step 5 -->

- **step 3**: the last product sums over an axis that is divided over the cores. So each core has a part of the sum, `mlp.p`, for the tokens of its board.
- **step 4**: an `all_reduce` adds the two parts on each board, over the fast bus.
- **step 5**: an `all_gather` joins the halves of the boards. Only this uses the slow cable.

What crosses a link follows from the axis on its level. A level that you do not name divides nothing, and all of its members compute the same.

`{"board,core": "ffn"}` divides one axis over both levels: each of the four cores has a quarter.

## A program with one step

With one axis over several levels, the plan adds up and gathers in one step for each level. A PyTorch program that calls `dist.all_reduce(y)` over all ranks does something else, so [`plan.follow`](../pytorch/answers.md) says `different`:

```text,wrap
nvswitch:ar1 is over the ranks [0, 1, 2, 3], and over [0, 1] in the plan. The plan does this in 2 steps, and the run in one over 4 ranks. To compare them, write these ranks as one level of the topology
```

With `Topology("chip").group("node", 4, "nvswitch")`, the plan has one step too. The last two sentences are only there if one level gives every rank the same pieces, and if the run has no exchange over a part of these ranks.

## As many as you want

Each level of devices can have its entry in the placement. This is a larger model, with a `batch` and two layers, on 2, 4 and 8 chips:

![The same model on 2, 4 and 8 chips. First ffn is divided: the columns of wide are cut for the two chips of a node. Then batch is divided too: its rows are cut for the two nodes of a rack. Then each of two racks gets one of the two layers.](../images/levels-grow.svg)

[Eight chips on three levels](../examples/levels.md) has this in Python.

## Next

[Check a placement](mistakes.md) shows what you see if something is wrong. [Read a plan](../plan.md) goes on.
