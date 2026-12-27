# Write a model

A model says what is computed, and nothing about devices. It is a Python function of tables of numbers, *tensors*, whose axes have names. This is the one from [Getting started](getting-started.md):

```python
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    up: {hidden, ffn},
    down: {ffn, hidden},
) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
```

- **In the brackets** `[tok, hidden, ffn]` are the names of all axes. Any names will do.
- **`{tok, hidden}`** are the axes of an input. Weights are inputs too, here `up` and `down`. `-> {tok, hidden}` are those of the result.
- **`build`** gives each axis its size: `hidden` has 4 entries everywhere. It reads the function and does not run it, so `print` does nothing in there.

## What a model can compute

| Python | Meaning |
|---|---|
| `dot(x, up, over=hidden)` | a matrix product: multiplies, and sums over `hidden`, which is gone from the result |
| `a + b`, `a - b`, `a * b`, `a / b` | for each number. One side has to have all axes of the other, so a bias `b: {hidden}` can be added to `x: {tok, hidden}` |
| `x * 0.5` | with a number |
| `silu(x)`, `exp(x)`, `sqrt(x)` | a function of each number |
| `softmax(x, over=tok)`, `sum(x, over=tok)` | along an axis |

`dot`, `softmax` and [all others](models/operations.md) are imported from `moonlet.ops`.

## Attention, by hand

This has two more things, a number that you give to `build`, and an axis with a second name:

```python
def attention[tok, hidden, hd, t](
    x: {tok, hidden},
    q: {hidden, hd},
    k: {hidden, hd},
    v: {hidden, hd},
    scale: float,
) -> {tok, hd}:
    asked = dot(x, q, over=hidden)
    # every token looks at every other one, so these get another name for their axis
    keys = rename(dot(x, k, over=hidden), tok, to=t)
    values = rename(dot(x, v, over=hidden), tok, to=t)
    weights = softmax(dot(asked, keys, over=hd) * scale, over=t)
    return dot(weights, values, over=t)


model = build(attention, {"tok": 8, "hidden": 6, "hd": 4}, scale=4**-0.5)
```

- **`scale: float`** has no axes, so it is a *setting*: its value is given to `build` by name. An axis is not a number, so a size that you want to multiply with is a setting too.
- **`rename(…, tok, to=t)`** gives an axis another name, and changes nothing else. Attention needs the tokens twice, once that look (`tok`) and once that are looked at (`t`), and a value cannot have the same axis twice.
- **`t`** is in the brackets like the others, and gets no size in `build`: it has that of `tok`. If you divide `tok`, the renamed axis is divided too, until something needs all of it.

The [whole file](../crates/frontend/python/examples/self_attention.py) divides this over two chips and compares it with NumPy. With heads, and a mask: [Attention, divided by heads](examples/attention.md).

## If something is wrong

`build` raises an error with the line of your file, before there are any devices. This is for `over=hiden`:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py .
sed 's/over=hidden/over=hiden/' small_mlp.py > wrong.py
python wrong.py 2>&1 | tail -4
-->
```console
wrong.py:17:33: there is no axis `hiden` in `mlp`
  | wide = silu(dot(x, up, over=hiden))
  |                             ^^^^^
  help: did you mean `hidden`?
```

If there are several mistakes, it shows all of them at once.

## Next

[Describe the devices](topologies.md).

To see that a model computes the same as a module of PyTorch: [A PyTorch module](examples/pytorch-module.md#is-it-really-the-same). Many weights [in one group](models/groups.md), [layers that repeat](models/layers.md) and settings are under [Larger models](advanced/models.md).
