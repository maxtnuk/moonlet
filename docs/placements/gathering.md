# When a step needs the whole axis

`softmax` needs all of the axis that it goes along. If it is divided, the compiler gathers it. [`plan.gathers`](../placements.md#if-the-compiler-gathers-something) says so, with the bytes:

```python
def scores[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return x + softmax(x, over=hidden)
```

```console,wrap
$ cp crates/frontend/python/examples/{small_mlp,scores}.py .
$ python -c '
> from scores import Placement, chips, compile, model
> plan = compile(Placement(model, chips, {"chip": "hidden"}))
> print(*plan.gathers)
> plan.show("gathered.html")'
scores.py:11:16: note: scores: 'softmax = softmax over hidden (x)' cannot read the pieces of x, so hidden is gathered over chip. Each chip receives 96 bytes and holds 192
  | return x + softmax(x, over=hidden)
  |            ^^^^^^^^^^^^^^^^^^^^^^^
  help: to write it in the placement: "x ->": "whole"
```

<!-- page: gathered.html at step 1 -->

- **step 1**: `nvswitch:ag1` gathers `x`. Each chip keeps its own piece of it too.
- **step 3**: `chip:e2` adds, and reads only a piece of `softmax`, because the other operand `x` is divided.

If all that read the value take the same piece of it already, there is a second line that [sends less](../plan/communication.md#all_to_all-divide-along-another-axis), and nothing else in the plan changes. For `x + y` with `chip: x.tok, y.h`:

```text
  help: to write it in the placement: y → whole
  help: to send less: y → chip: tok. Each chip then receives 32 bytes, because all that read y take only this piece
```

It is only said, and not done, because the whole program can take longer with another line than without it.

In the table of `moonlet show`, this is `gives 96, holds 192`: the bytes that a chip has before the line and after it.

The rule is: gather one operand if that is enough, and as little as makes the instruction possible, counted in the bytes that a device then has of it. Time is not estimated. So

- an axis that has to be whole is gathered, and the others stay divided. This also holds for an axis that `cut` or `join` goes along;
- of two operands that do not fit each other, the smaller one is gathered, and the right one if they have the same size. In attention that is divided by tokens, these are `k` and `v`, while `q` and the scores stay divided;
- an axis with only an upper bound counts with that;
- an operand is also gathered if the other one would need more padding than a plan can add. `flatten` can make such an axis: 6 heads of 3 cells over 4 chips are 24 cells with padding, and 18 cells are padded to 20.

A value is gathered once for all steps that read it in this way, and without its padding. It is not divided again, but a step whose other operand is divided reads only that piece. If this moves more than you want, divide another axis, or [say what becomes of the value](again.md).

## When the compiler stops

Then the error names the step in your Python file, and the line of the placement that divides what it reads. [Mistakes in a placement](mistakes.md) has an example, with two axes that `flatten` puts together.

It stops instead of gathering

- if an axis is taken apart or put together (`unflatten`, `flatten`) and a device would not have one run of the cells, because dividing the right one of these axes needs no communication;
- if the layers of a `repeat` do not give back values that are divided like those they get.
