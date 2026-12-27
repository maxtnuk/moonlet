# Write a convolution or a pooling

Both are made of a `window`, and of what is done with it. A convolution of 3 × 3 is [among the examples](../examples/convolution.md). These are a filter for each channel, and max pooling:

```python
# each channel by itself, and no token sees a later one
def filtered[tok, channel, k](x: {tok, channel}, w: {channel, k}) -> {tok, channel}:
    return sum(window(x, tok, to=(tok, k), size=4, before=3) * w, over=k)


# the largest of 3 rows, for every second row
def pooled[row, channel, out, a](x: {row, channel}) -> {out, channel}:
    return amax(window(x, row, to=(out, a), size=3, stride=2, before=1, after=1), over=a)
```

`size` is the number of entries in a window, and `before` how many entries there can be before the first one. So in `filtered`, each `tok` has a window with itself and the 3 tokens before it, along the new axis `k`.

## The text of it

`print(build(…).text)` for the two, with small sizes:

<!-- run: python crates/frontend/python/examples/windows.py -->
```console
dim tok:8, channel:2, k:4

filtered(x : {tok, channel}, w : {channel, k}) -> {tok, channel}:
  return sum(window(x, tok -> tok, k:4, before=3) * w, over=k)

dim row:8, channel:2

pooled(x : {row, channel}) -> {out, channel}:
  return amax(window(x, row -> out, a:3, stride=2, before=1, after=1), over=a)
```

`window(x, row -> out, a:3, stride=2, dilation=1, before=1, after=1)` gives a value with the axes `out` and `a` where `row` stood: entry `a` of window `out` is entry `out * 2 + a * 1 - 1` of `row`. The last four can be left out, and are then 1, 1, 0 and 0. What is done with a window is not a part of it: a product for a convolution, or `amax` for a pooling. `size=4` of Python is `k:4` here.

- **`before` and `after`** are entries that do not exist, before the first one and after the last one. As with a condition, a sum goes only over the others, and so do `amax` and `softmax`. So a sum treats them as 0 and `amax` as −∞.
- **The size of `out`** is computed if it is not known, and checked if it is. `out` can be `row` itself if there are as many windows as entries.
- **Two axes** need two windows, one in the other.
- **Patches of an image** are windows with a `stride` as large as their `size`: `window(window(image, high, to=(row, r), size=4, stride=4), wide, to=(col, c), size=4, stride=4)`. Two `unflatten` give the same cells, but `plan.follow` only knows `F.conv2d` as windows.
- **An axis with only an upper bound** can have windows that end at each entry, such as `k:4` with `before=3`, and no others.

Try it: `python crates/frontend/python/examples/windows.py`, [the whole file](../../crates/frontend/python/examples/windows.py)
