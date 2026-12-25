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

- **step 3**: the last product sums over an axis that is divided over the cores. So each core has a part of the sum, `mlp.p`, for the tokens of its board.
- **step 4**: an `all_reduce` adds the two parts on each board, over the fast bus.
- **step 5**: an `all_gather` joins the halves of the boards. Only this uses the slow cable.

A level that you do not name divides nothing, and all of its members compute the same.

`{"board,core": "ffn"}` divides one axis over both levels: each of the four cores has a quarter.

## A program with one step

With one axis over several levels, the plan adds up and gathers in one step for each level. A PyTorch program often calls `dist.all_reduce(y)` over all ranks once. If every rank ends with the same cells and complete sums, [`plan.follow`](../pytorch/answers.md) says `matches`, with a note:

```text,wrap
the run adds over all 4 ranks in one step, the plan in two (nvswitch:ar1, ib:ar2). The last digits can differ
```

The same holds for more steps than in the plan, and for another order. A sum can also have a `reduce_scatter`, and later an `all_gather` of its pieces, among its steps. The answer is `different` if a part is left out or added twice, if pieces are joined in another order, or if the plan reads the value between its steps.

An estimate of the plan is for its own steps, and not for those of the program.

## As many as you want

Each level of devices can have its entry in the placement. This is a larger model, with a `batch` and two layers, on 2, 4 and 8 chips:

![The same model on 2, 4 and 8 chips. First ffn is divided: the columns of wide are cut for the two chips of a node. Then batch is divided too: its rows are cut for the two nodes of a rack. Then each of two racks gets one of the two layers.](../images/levels-grow.svg)

[Eight chips on three levels](../examples/levels.md) has this in Python.

## Next

[Mistakes in a placement](mistakes.md) shows what you see if something is wrong. [Read a plan](../plan.md) goes on.
