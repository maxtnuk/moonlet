# Choose element types in Python

How the cells of a tensor are stored stands after its shape, with an `@`:

```python
from moonlet.dtypes import bf16, f32, i32


def net[tok, vocab, hidden](ids: {tok} @ i32, p: Net[vocab, hidden] @ bf16) -> {tok, hidden} @ bf16:
    x = take(p.embed, ids, over=vocab)
    y = rmsnorm(convert(x, to=f32), over=hidden)
    return convert(y, to=bf16)
```

- `Net[…] @ bf16` is for all weights in the group that do not say their own.
- An input or weight that says nothing is `f32`. A function that is called takes what it is given; if it says an element type, it must be given that one.
- Nothing is converted by itself: `a * b` needs the same type on both sides.
- `DType("nvfp4")` is one that another program adds. If cells along an axis share a scale, write `nvfp4(hidden)`. `check` and `compile` in this package know only the types in `moonlet.dtypes`.
