# Use an operation of your own

> **Provisional:** the line that defines an instruction [may change or go away](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines).

Is it a formula of the operations that there are, such as `sigmoid`? Then [write a function](operations.md#not-in-the-list), and every device can run it. `op` is only for what [a device program of yours](../extending/instruction.md) computes, such as `floor`, which rounds down.

`op` says which shapes go into an operation and come out, and what happens to each axis. The name and the inputs are those of the function below it. This is a whole file:

```python
"""A model with two operations that moonlet does not have."""

from moonlet.model import build
from moonlet.ops import Axis, NewAxis, op, take
from moonlet.weights import Tensor


@op("x{*} -> {*}")
def floor(x: Tensor): ...


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def largest(x: Tensor, *, over: Axis, k: NewAxis): ...


def strongest[tok, expert, best](x: {tok, expert}, weight: {expert}) -> {tok, best}:
    v, i = largest(floor(x), over=expert, k=(best, 2))
    return v * take(weight, i, over=expert)


if __name__ == "__main__":
    print(build(strongest, {"tok": 8, "expert": 6}).text, end="")
```

It prints the model as text:

<!-- run: python crates/frontend/python/examples/own_operation.py -->
```console
dim tok:8, expert:6

op floor x{*} -> {*}
op largest x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

strongest(x : {tok, expert}, weight : {expert}) -> {tok, best}:
  v, i = largest(floor(x), over=expert, k=best:2)
  return v * weight[expert=i]
```

- `{*, over}` is a shape with the axis `over` and any others. `whole over` says that a device needs all of that axis. `{*, k} i32` has whole numbers.
- The head repeats the definition for your editor: values first, and after the `*` what a call says by name. If the two differ, `build` shows the head that fits.
- A new axis gets its size in the call: `k=(best, 2)`. For `n=number` and `eps=decimal`, the head has `n: int` and `eps: float`, which can have a default.
- The model does not say what is computed, so the body is `...` or a text about the operation. A formula there is refused.

## In the text of a model

There it is an `op` line, as above, before or after the functions.

- It says which shapes go in and come out, and not what is computed.
- It is the line of a plan ([SPEC-PROVISIONAL 3](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines)), and `moonlet compile` writes it there too. In a model, `->` and `<=` can stand for `→` and `≤`. The blanks have to be as shown.
- The line does not say which cells come first. That is up to the program that computes it: [`sort` of the example](../../examples/sort-top-k) has the smallest first, `[2, 9, 5]` → `[2, 5, 9]`.
- The call follows from the line: the values in order, then axes and numbers by name, `k=best:2` for a new axis, and a name on the left for each result.
- If an axis that has to be `whole` is divided, the compiler stops.
- `linear x` says that `x` can be a partial sum. The compiler does not use this: it completes every sum before it is read. It is for plans that are written by hand.
- Its name cannot be that of a function or of an instruction that there is already.
- To run the result, a device program must [compute the operation](../extending/instruction.md).

Try it: `python crates/frontend/python/examples/own_operation.py`, [the whole file](../../crates/frontend/python/examples/own_operation.py)
