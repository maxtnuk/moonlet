# Leave a size open

`UpTo(4096)` gives only an upper bound, and the model is compiled once for all sizes up to it:

```python
from moonlet.model import UpTo, build
from moonlet.ops import dot, softmax


def logits[tok, hidden, vocab](x: {tok, hidden}, w: {hidden, vocab}) -> {tok, vocab}:
    return softmax(dot(x, w, over=hidden), over=vocab)


model = build(logits, {"tok": UpTo(4096), "hidden": 64, "vocab": 1000})
```

The size is found in the inputs when the program starts. A run uses only the memory that this size needs, and refuses larger inputs. In the text, the bound is `..4096`:

```console
$ python crates/frontend/python/examples/open_size.py
dim tok:..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}) -> {tok, vocab}:
  return softmax(x *[hidden] w, over=vocab)
```

Weights in a group cannot have such an axis, because they are the same in every run. Neither can it be the axis of repeated layers, be taken apart or put together with others, or be read at one entry.
