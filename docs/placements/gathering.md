# When a step needs the whole axis

If a step needs all of an axis that is divided, the compiler gathers it, and says so in `plan.gathers`. [Write a placement](../placements.md#if-the-compiler-gathers-something) has an example with a `softmax`, and a picture. This page has the rule, and what you can do about it.

## If a piece would do

If all that read the value take the same piece of it already, the note has a second help, which [sends less](../plan/communication.md#all_to_all-divide-along-another-axis), and nothing else in the plan changes. For `x + y` with `chip: x.tok, y.h`:

```text
  help: to write it in the placement: `y → whole`
  help: to send less: `y → chip: tok`. Each `chip` then receives 32 bytes, because all that read `y` take only this piece
```

It is only said, and not done, because the whole program can take longer with another line than without it.

The bytes in a note, `receives 96 bytes and holds 192`, are `gives 96, holds 192` in the table of `moonlet show`: what a chip has before the line, and after it.

## The rule

Gather one operand if that is enough, and as little as makes the instruction possible, counted in the bytes that a device then has of it. Time is not estimated. So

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
