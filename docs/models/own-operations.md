# Use an operation of your own

> **Provisional:** the line that defines an instruction [may change or go away](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines).

Is it a formula of the operations that there are, such as `sigmoid`? Then [write a function](operations.md#not-in-the-list), and every device can run it. `op` is only for what [a device program of yours](../extending/instruction.md) computes, such as `floor`, which rounds down.

Write its shapes as in a model function, and `@op` above it. This is a whole file:

```python
"""A model with two operations that moonlet does not have."""

from moonlet.dtypes import i32
from moonlet.model import build
from moonlet.ops import op, take


@op
def floor[*rest](x: {*rest}) -> {*rest}: ...


@op(whole="over", at_most={"k": "over"})
def largest[*rest, over, k](x: {*rest, over}) -> ({*rest, k}, {*rest, k} @ i32): ...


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

- **`*rest`** stands for all other axes, whatever they are. Devices can divide those, and every result has them.
- **An axis with a name** is one that a call gives: `over=expert`. The head has no argument for it. Its name cannot be that of an input too.
- **An axis that only results have**, such as `k`, is made by the call, with its size: `k=(best, 2)`.
- **Numbers** stand after a `*`, and can have a default: `def clip[*rest](x: {*rest}, *, n: int, eps: float = 1e-6) -> {*rest}: ...`
- **The body** is `...` or a text about the operation. The model does not say what is computed, so a formula there is refused.

`@op` says what happens to the axes with a name. For several, write `whole=("a", "b")`:

| Rule | Meaning | In the `op` line |
|---|---|---|
| `whole="over"` | A device needs all of `over`. This also holds without a rule | `whole over` |
| `sum="over"` | The operation adds up along `over`, so a device with a piece of it has a part of the sum | `sum over` |
| `at_most={"k": "over"}` | The new axis `k` takes the place of `over`, and is not longer. Every new axis needs this | `k <= over` |
| `linear="x"` | `x` can be a partial sum, and the result is one then | `linear x` |
| `linear=(("a", "c"), ("b", "c"))` | `a` and `c` together can be partial sums, or `b` and `c`, as in a · b + c | `linear (a, c), linear (b, c)` |

The rules stand in the line in the order in which you write them, and the axes in that of the shapes, with `*` first.

Three things of an `op` line have no form in Python yet: an axis with a name that can be divided and stays (`keep out`), a rule for `*`, and a list of axes (`contract...`).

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
