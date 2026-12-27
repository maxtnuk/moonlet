# A convolution

A convolution of 3 × 3, with 4 channels in and 4 out, on two chips. It can be divided by the channels that come out, or by those that go in.

This is the model, with the devices:

```python
def conv[n, into, out, row, col, a, b](
    x: {n, into, row, col},
    w: {out, into, a, b},
) -> {n, row, col, out}:
    rows = window(x, row, to=(row, a), before=1, after=1)
    both = window(rows, col, to=(col, b), before=1, after=1)
    return dot(both, w, over=(into, a, b))


model = Model(conv, {"n": 2, "into": 4, "out": 4, "row": 8, "col": 8, "a": 3, "b": 3})
chips = Topology("chip").group("node", 2, "nvswitch")
```

- **`window`** copies the neighbours of each cell. `to=(row, a)` keeps `row`, and adds an axis `a` for the 3 rows around each one. `before=1, after=1` is a border of one row, which counts as 0.
- **Two windows,** one after the other, give the 3 × 3 cells around each cell.
- **`dot`** multiplies them with the filters, and sums over the channels that go in and both axes of the window.

`w` has a filter for each channel that comes out. The axis of the channels that go in is called `into`, because `in` is a word of Python.

A plan for each of the two axes is made, drawn and run, and its result compared with that of NumPy on one device:

```python
    for axis in ("out", "into"):
        plan = Placement(model, chips, {"chip": axis}).compile()
        plan.show(f"conv-{axis}.html")
        with plan.start(w=w) as devices:
            y = np.asarray(devices.run(x=x))
        print(axis, y.shape, np.allclose(y, in_numpy(x, w), atol=1e-5))
```

It prints the axis, the shape of the result, and whether it is the same:

<!-- run:
cp crates/frontend/python/examples/convolution.py .
python convolution.py
-->
```console
out (2, 8, 8, 4) True
into (2, 8, 8, 4) True
```

## Divided by the channels that come out

Each chip has half of the filters, all of `x`, and computes half of the result:

<!-- page: conv-out.html at step 41 -->

- **step 41**: the `matmul`. A chip reads all windows and half of the filters, and makes half of the channels of `conv`.
- **step 42**: an `all_gather` joins the two halves.

All steps before copy the neighbours of each cell.

## Divided by the channels that go in

Each chip has only half of `x`, and half of each filter:

<!-- page: conv-into.html at step 41 -->

- **step 41**: the same `matmul` sums over the divided axis now. So a chip makes all channels, but only a part of the sum `conv`.
- **step 42**: an `all_reduce` adds the two parts.

## Which one?

| Divided | A chip loads | A chip sends |
|---|---|---|
| `out` | 2336 bytes: all of `x`, half of `w` | 1024 bytes: half of the result |
| `into` | 1312 bytes: half of both | 2048 bytes: a part of the whole result |

The first one sends half as much, and the second one needs less memory for `x`.

To divide the image itself, by `row`, a chip needs only the edge rows of its neighbour. Moonlet cannot do that yet: every chip would get all windows. The page about [windows](../models/windows.md) has strides, padding and pooling.

Try it: `python crates/frontend/python/examples/convolution.py`, [the whole file](../../crates/frontend/python/examples/convolution.py)
