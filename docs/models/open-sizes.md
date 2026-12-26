# Leave a size open

If the number of tokens differs from run to run, give `build` only an upper bound, `UpTo(4096)`. The model is compiled once for all sizes up to it: `build(logits, {"tok": UpTo(4096), "hidden": 64, "vocab": 1000})`, with `from moonlet.model import UpTo, build`.

The size is found in the inputs when the program starts. A run uses only the memory that this size needs, and refuses larger inputs. In the text, the bound is `..4096`. This is [`open_size.py`](../../crates/frontend/python/examples/open_size.py):

```console
$ python crates/frontend/python/examples/open_size.py
dim tok:..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}) -> {tok, vocab}:
  return softmax(x *[hidden] w, over=vocab)
```

## What it cannot do

- **Weights in a group** cannot have such an axis, because they are the same in every run. Neither can it be the axis of repeated layers.
- **It cannot be** taken apart, put together with others, cut, joined, or read at one entry. Of [windows](windows.md), only those that end at each entry can go along it.
- **It works in** `start`, `moonlet run` and `build`, but not yet in `run --times`, in [`moonlet same` for two plans](../commands/same-plans.md) and in `plan.follow`.

The rules are in [SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts).
