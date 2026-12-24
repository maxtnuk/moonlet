# Write a convolution or a pooling

Both are made of a `window`, and of what is done with it. This is a convolution of 3 × 3:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat convolution.logical.moonlet
conv(x : {n:2, in:3, row:8, col:8}, w : {out:4, in, a:3, b:3}):
  rows = window(x, row -> row, a:3, before=1, after=1)
  both = window(rows, col -> col, b:3, before=1, after=1)
  return both *[in, a, b] w
$ moonlet show convolution.logical.moonlet
conv(x : {n:2, in:3, row:8, col:8} f32, w : {out:4, in:3, a:3, b:3} f32):
  rows = window x {row → row, a:3, before=1, after=1}
  both = window rows {col → col, b:3, before=1, after=1}
  conv = both ·[in, a, b] w
  return conv
```

`window(x, row -> out, a:3, stride=2, dilation=1, before=1, after=1)` gives a value with the axes `out` and `a` where `row` stood: entry `a` of window `out` is entry `out * 2 + a * 1 - 1` of `row`. The last four can be left out, and are then 1, 1, 0 and 0. What is done with a window is not a part of it:

```text
y = window(x, tok -> out, k:4) *[k, in] w  # convolution
y = sum(window(x, tok -> tok, k:4, before=3) * w, over=k)  # each channel by itself, and no token sees a later one
y = amax(window(x, row -> out, a:3, stride=2, before=1, after=1), over=a)  # max pooling
```

- **`before` and `after`** are entries that do not exist, before the first one and after the last one. As with a condition, a sum goes only over the others, and so do `amax` and `softmax`. So a sum treats them as 0 and `amax` as −∞.
- **The size of `out`** is computed if it is not known, and checked if it is. `out` can be `row` itself if there are as many windows as entries.
- **Two axes** need two windows, one in the other.
- **An axis with only an upper bound** can have windows that end at each entry, such as `k:4` with `before=3`, and no others.
