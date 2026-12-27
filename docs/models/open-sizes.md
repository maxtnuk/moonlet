# Leave a size open

If the number of tokens differs from run to run, give `Model` only an upper bound, `UpTo(4096)`. The model is compiled once for all sizes up to it:

```python
def logits[tok, hidden, vocab](x: {tok, hidden}, w: {hidden, vocab}) -> {tok, vocab}:
    return softmax(dot(x, w, over=hidden), over=vocab)


model = Model(logits, {"tok": UpTo(4096), "hidden": 64, "vocab": 1000})
```

`UpTo` is from `moonlet.model`, as `Model` is.

The size is found in the inputs when the program starts. A run uses only the memory that this size needs, and refuses larger inputs. In the text, `print(model.text)`, the bound is `..4096`:

<!-- run: python crates/frontend/python/examples/open_size.py -->
```console
dim tok:..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}) -> {tok, vocab}:
  return softmax(x *[hidden] w, over=vocab)
```

Not every axis can be left open, and not every command takes such a plan: [what it cannot do](../limits/model.md#a-size-that-is-left-open). The rules are in [SPEC 1.3](../../SPEC.md#13-sizes-that-are-known-when-the-program-starts).

Try it: `python crates/frontend/python/examples/open_size.py`, [the whole file](../../crates/frontend/python/examples/open_size.py)
