# Run a plan

`plan.start` starts one process on this computer for each device. Each one does its lines of the plan, and exchanges values with the others. This is from the file of [Getting started](getting-started.md):

```python
    with plan.start(up=up, down=down) as devices:
        y = np.asarray(devices.run(x=x))
```

- **`start`** gets the inputs that stay the same, such as weights. Each device keeps its piece of them.
- **`run`** gets the others, and gives the whole result. You choose which: `x` could be in `start`, and `up` in `run`. It can be called as often as you like, each time with another `x`.
- **A weight `up` in [a group](models/groups.md) `p`** is `p_up=up`, or `{"p.up": up}` in a dictionary before the others. Both work in `start` and in `run`. If a group is there [for each layer](models/layers.md), each layer has a weight of its own: `{"p.layers.up@0": up0, "p.layers.up@1": up1}`.
- **At the end of `with`** the processes end.

This is for finding out whether a plan is right. It is on the CPU, and not fast.

## Inputs of your own

An input is always the whole value: each device takes its piece from it. Its axes are in the order of the model, so `x: {tok, hidden}` with 8 tokens is an array of shape (8, 4).

An input is `float32` if the model does not say anything else, and nothing is rounded. NumPy makes `float64` by itself, and a number that does not fit into `float32` is refused. So write `.astype("float32")`. A missing input or a wrong shape raises `ValueError`, which says what is wrong.

If a model has more than one result, `run` gives them all: `y, z = devices.run(x=x)`.

## Is it right?

To see that dividing changes nothing, run the same model on one device:

```python
"""The model of small_mlp.py on two chips and on one: both have to give the same."""

import numpy as np
from small_mlp import model, placement

from moonlet.placement import Placement, compile
from moonlet.topology import Topology

one_chip = Topology("chip").group("node", 1, "nvswitch")
random = np.random.default_rng(1)
inputs = {
    "x": random.normal(size=(8, 4)).astype("float32"),
    "up": random.normal(size=(4, 16)).astype("float32"),
    "down": random.normal(size=(16, 4)).astype("float32"),
}


def result(placement):
    with compile(placement).start() as devices:
        return np.asarray(devices.run(inputs))


if __name__ == "__main__":
    print(np.allclose(result(placement), result(Placement(model, one_chip)), atol=1e-5))
```

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ cp crates/frontend/python/examples/one_chip.py .
$ python one_chip.py
True
```

The last digits can differ, because the numbers are added in another order.

You need not do this for every placement. `compile` compares each plan with the model, without running it, and raises an error if it computes something else.

## With your own model

1. Copy `small_mlp.py`, and write [your model](models.md) into it, with the size of each axis.
2. Choose [the devices](topologies.md) and [the placement](placements.md).
3. Make the inputs, with the shapes of the model.
4. Look at the page of `plan.show` to see what the devices do.

## Next

[All examples](examples.md) has more to copy from. A cache that stays on the devices is in [Run a model for every token](running/tokens.md).

To find out what takes the time: [Compare and make faster](advanced/faster.md). To run a plan with the command `moonlet`, or with a program of your own: [More ways to run](advanced/running.md).
