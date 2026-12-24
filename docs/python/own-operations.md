# Define an operation in Python

`op` says which shapes go into an operation and come out, and what happens to each axis. The name and the inputs are those of the function below it. This is [`examples/own_operation.py`](../../crates/frontend/python/examples/own_operation.py):

```python
"""A model with two operations that moonlet does not have."""

from moonlet.model import build
from moonlet.ops import Axis, NewAxis, op, take
from moonlet.weights import Tensor


@op("x{*} -> {*}")
def gelu(x: Tensor): ...


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def largest(x: Tensor, *, over: Axis, k: NewAxis): ...


def strongest[tok, expert, best](x: {tok, expert}, weight: {expert}) -> {tok, best}:
    v, i = largest(gelu(x), over=expert, k=(best, 2))
    return v * take(weight, i, over=expert)


if __name__ == "__main__":
    print(build(strongest, {"tok": 8, "expert": 6}).text, end="")
```

```console
$ python crates/frontend/python/examples/own_operation.py
dim tok:8, expert:6

op gelu x{*} -> {*}
op largest x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

strongest(x : {tok, expert}, weight : {expert}) -> {tok, best}:
  v, i = largest(gelu(x), over=expert, k=best:2)
  return v * weight[expert=i]
```

- `{*, over}` is a shape with the axis `over` and any others. `whole over` says that a device needs all of that axis. `{*, k} i32` has whole numbers. [The logical program](../models/own-operations.md) has the same line.
- The head repeats the definition for your editor: values first, and after the `*` what a call says by name. If the two differ, `build` shows the head that fits.
- A new axis gets its size in the call: `k=(best, 2)`. For `n=number` and `eps=decimal`, the head has `n: int` and `eps: float`, which can have a default.
- There is nothing to run, so the body is `...` or a text about the operation.
