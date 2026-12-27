# Results that are computed cell by cell

If [`plan.follow`](answers.md) meets a step that it does not know, it can still compare the results. It computes them with random inputs, once as the recording says and once as the plan says. PyTorch is not needed for this.

It starts from the last tensors that are values of the plan, and goes through the steps that are not understood, and through the exchanges after them, over all ranks.

- **A cell that differs** by more than rounding explains makes the answer `different`:

  ```text,wrap
  cell [0, 3] of `y` is 0.25, and 0.5 in the plan, for random inputs that follow makes
  ```

- **A cell that is NaN,** where the plan has a number, makes it `different` too, if it is NaN for all of these inputs. The line is the one that made the first NaN, such as the `softmax` of a token that sees nothing:

  ```text,wrap
  layer.py:16: a `softmax` over cells that are all `-inf`, which gives NaN. Cell [0, 0] of `y` at record.py:10 is NaN because of it, and a number in the plan, for all inputs that follow tries
  ```

- **If all cells of all results are equal,** the answer is `looks equal`. This also holds if a value on the way was another one, and a later step made up for it, such as a sum with equal copies that is divided by their number. It says nothing of the communication.
- **If they cannot be computed,** the answer is `unclear`. [The reasons](unclear.md#when-the-result-cannot-be-computed) are on another page.

## Which inputs are tried

| Numbers | What they show |
|---|---|
| ordinary ones, positive and negative | most mistakes |
| between 0 and 1 | steps that have no result for negative numbers, such as a root |
| near 0.001 | an eps |
| near 1000 | a bound |
| some inputs large and others small, and the other way round | a `maximum x, w` that the run leaves out |
| negative ones | a mistake in the largest of many cells, which is seldom negative by chance |

These are seven sets. If the tensors are small, all of them are done eight times, with new numbers.

**Numbers of rows,** such as tokens, are first the last row, the first one, and those on both sides of a `clamp_max` or a `clamp_min` of the plan. Then come all others, as far as the input has cells. So `ids.clamp(max=2)` for `max=3` is `different`.

## Writes to a part of a tensor

A write such as `out[2:4] += x` changes the whole tensor and its other views too. This is followed if the recording has the operations that made them from one another. An input is taken to have a cell of its own in every place.

## What this misses

A difference that these inputs do not show:

- a very small eps, such as 1e-12;
- a bound beyond some thousands;
- a scale that is negative, because inputs without axes are always positive here;
- in a large table, a wrong row that no token of these inputs asks for.

So `looks equal` is no proof. [Write the step in a form that is known](answers.md#after-looks-equal-or-unclear), and the answer can become `matches`.
