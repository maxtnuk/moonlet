# Getting started

This page divides a small model over two chips and runs it, with one Python file. If you already have a program in PyTorch, read [Check a PyTorch layer, step by step](pytorch.md) instead.

You need Python 3.14, NumPy and the package, which is [installed](install.md) from the folder of the repository:

```bash
pip install numpy ./crates/frontend/python
```

## 1. Run it

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ python small_mlp.py
(8, 4) True
```

The model ran in two processes, one for each chip. The result has 8 × 4 numbers, and `True` says that they are the same as without dividing anything. This is the file:

```python
"""A small model, divided over two chips."""

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


# the model: what is computed
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    up: {hidden, ffn},
    down: {ffn, hidden},
) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})

# the devices: two chips, joined by a link
chips = Topology("chip", node=Level(2, "nvswitch"))

# the placement: each chip gets a piece of ffn
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    plan = compile(placement)
    plan.show("mlp.html")

    # run it on this computer, with a process for each chip
    random = np.random.default_rng(0)
    x = random.normal(size=(8, 4)).astype("float32")
    up = random.normal(size=(4, 16)).astype("float32")
    down = random.normal(size=(16, 4)).astype("float32")
    with plan.start(up=up, down=down) as devices:
        y = np.asarray(devices.run(x=x))

    # the same without dividing anything
    h = x @ up
    print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down, atol=1e-5))
```

## 2. The model

`mlp` says what is computed, as if there were one device. `x`, `up` and `down` are tables of numbers, *tensors*, whose axes have names: `{tok, hidden}`.

- `dot(x, up, over=hidden)` is a matrix product. It multiplies, and sums over `hidden`.
- `silu` is a function of each number.
- `build` gives each axis its size. It reads the function, and never runs it.

## 3. The devices

`Topology` says which devices there are. What computes is called `chip` here, and a `node` is two of them, joined by a link called `nvswitch`. The three names are yours.

## 4. The placement

`{"chip": "ffn"}` means: divide the axis `ffn` over the chips. So each chip has half of `up` and half of `down`. `x` has no `ffn`, so both chips have all of it.

`compile` makes a *plan* from this: what every chip computes, and what they send to each other.

## 5. What the chips do

`plan.show` has written the plan as a page. Open `mlp.html` in a browser, or play with it here:

<!-- page: mlp.html at step 3 -->
![Both chips have all of x, and half of up, wide and down. Each gets a part of the last sum, mlp.p. The links add the two parts, and both chips have the whole mlp.](images/two-chips.svg)

- **step 1**: each chip multiplies `x` with its half of `up`.
- **step 3**: the product with `down` sums over the divided axis. Each chip has only half of it, so `mlp.p` is a part of the sum, drawn with stripes.
- **step 4**: an `all_reduce` adds the two parts, and both chips have the whole `mlp`. You did not write this step. It follows from the placement.

## 6. Running

`plan.start` starts the processes and gives them the weights. `devices.run` takes the other inputs, and can be called again and again. All of it is on the CPU of this computer, to see that a plan is right. It is not fast.

## 7. Divide another axis

Write `"hidden"` in place of `"ffn"`. Here `sed` does it, in a copy:

```console
$ sed 's/"chip": "ffn"/"chip": "hidden"/; s/mlp.html/hidden.html/' small_mlp.py > hidden.py
$ python hidden.py
(8, 4) True
```

The result is the same, and the chips take another way to it:

<!-- page: hidden.html at step 2 -->

- **step 2**: now the first product sums over the divided axis. So an `all_reduce` comes here, and adds up `wide_dot`, which is four times as large as the result.
- **step 5**: each chip has made half of the result, and an `all_gather` joins the halves to `mlp`.

Both placements are right, but this one sends more. Moonlet does what you write and looks for no better placement. [Compare and make faster](advanced/faster.md) helps you to choose.

## Next

Change the model, the number of chips or the placement in the file, and look at the page again.

- [Write a model in Python](python.md) says what a model can have.
- [Compile for several devices from Python](python/compile.md) says what a topology and a placement can have.
- [Run a model for every token](python/run.md) keeps a cache on the devices.
