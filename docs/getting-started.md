# Getting started

This page divides a small model over two chips and runs it, with one Python file. If you already have a program in PyTorch, read [Check a PyTorch layer, step by step](pytorch.md) instead.

You need Python 3.14, NumPy and the package, [installed](install.md) from a copy of the repository. In its folder:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install numpy ./crates/frontend/python
```

## 1. The file and what it prints

This is all of [`small_mlp.py`](../crates/frontend/python/examples/small_mlp.py):

```python
"""A small model, divided over the chips of a node."""

import numpy as np

from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


# the model: what is computed
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    up: {hidden, ffn},
    down: {ffn, hidden},
) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})

# the devices: a node of 2 chips, joined by a link
chips = Topology("chip").group("node", 2, "nvswitch")

# the placement: each chip gets a piece of ffn
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    plan = placement.compile()
    print(plan)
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

Run it once, in the same folder. What it prints is explained below:

```console
$ python crates/frontend/python/examples/small_mlp.py
2 chips, all do the same
  each has   x: tok 8, hidden 4, f32
             up: hidden 4, ffn 8 of 16, f32
             down: ffn 8 of 16, hidden 4, f32
  computes   dot, silu, dot
  sends      all_reduce of mlp, 128 bytes
(8, 4) True
```

## 2. The model

`mlp` says what is computed, as if there were one device. `x`, `up` and `down` are tables of numbers, *tensors*, whose axes have names: `{tok, hidden}`.

- `dot(x, up, over=hidden)` is a matrix product. It multiplies, and sums over `hidden`.
- `silu` is a function of each number.
- `Model` gives each axis its size. It reads the function, and never runs it.

## 3. The devices

`Topology` says which devices there are. What computes is called `chip` here, and a `node` is `2` of them, joined by a link called `nvswitch`. The three names are yours. For four chips, write `4`.

## 4. The placement

`{"chip": "ffn"}` means: divide the axis `ffn` over the chips. So each chip has half of `up` and half of `down`. `x` has no `ffn`, so both chips have all of it. If a size does not come out even, Moonlet [pads it with zeros](placements/uneven.md), which are in no result.

`placement.compile()` makes a *plan* from this: what every chip computes and sends.

## 5. What the chips do

`print(plan)` wrote the lines above. Both chips do the same: each has all of `x` and 8 of the 16 entries of `ffn`, as [`f32`](models/types.md), computes three steps, and sends one value.

`plan.show` drew every step, as the page `mlp.html`:

<!-- page: mlp.html at step 3 -->
![Each chip has all of x, half of up, wide and down, and a part of the last sum. The links add the parts.](images/two-chips.svg)

- **step 1**: each chip multiplies `x` with its half of `up`.
- **step 2**: each chip computes `silu` of its half, which is `wide`.
- **step 3**: the product with `down` sums over the divided axis. Each chip has only half of it, so its `mlp` is a part of the sum: *value 1 of 2 parts*, drawn with stripes.
- **step 4**: an `all_reduce` adds the two parts, and `mlp` is complete. This step follows from the placement.

In small numbers, chip 0 has `[3, 4]`, chip 1 `[10, 12]`, and the result is `[13, 16]`. There are [other states](plan/states.md):

![An all_reduce adds 3 and 10, and 4 and 12.](images/part-of-a-sum.svg)

## 6. Running

`plan.start` starts the processes and gives them the weights. `devices.run` takes the other inputs, as often as you like. All of it is on the CPU of this computer, to see that a plan is right, and not fast.

The last line, `(8, 4) True`, says that the result has 8 × 4 numbers, and dividing changed none.

## 7. Divide another axis

Only the placement changes:

```python
placement = Placement(model, chips, {"chip": "hidden"})
```

The result is the same, made in another way:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py .
sed 's/"chip": "ffn"/"chip": "hidden"/; s/mlp.html/hidden.html/' small_mlp.py > hidden.py
python hidden.py | tail -n 1 | diff - <(echo "(8, 4) True")
-->

<!-- page: hidden.html at step 2 -->
![An all_reduce adds parts of a sum, and an all_gather joins halves.](images/divided-hidden.svg)

- **step 2**: the first product sums over the divided axis. So an `all_reduce` adds up `wide_dot`, the product in the line for wide.
- **step 5**: each chip has made half of the result, and an `all_gather` joins the halves to `mlp`.

Both are right, but this one sends more: [Compare and make faster](advanced/faster.md) helps you to choose.

## Next

- [Write a model](models.md) begins the pages for a model of your own.
- [All examples](examples.md) to copy from.

Most other pages need no terminal. A last line *Try it* starts in the same folder.
