# Reasons for an unclear answer

`plan.follow` met something that it does not know, and could not compute the result either. That is no mistake of your program for sure. The line below the answer names the first such place.

First try what is in [Read the answer of a comparison](answers.md#after-looks-equal-or-unclear).

## When the result cannot be computed

If a step is not known, small tensors with random inputs are computed on both sides, [cell by cell](cells.md). The answer still stays `unclear`

- if no cell differs, but some of the random inputs give no number, such as the root of a negative one. Negative inputs alone may do that, since many formulas have no result for them;
- if rounding could hide more than a thousandth of the largest cell, as in `bf16`, or in `f32` after several norms and a `softmax`. Then the answer says so: compare again with smaller sizes such as 8 for `hidden`, or in `f64`. The plan needs that too, as `x: {tok, hidden} @ f64` for each input;
- after more than 16,777,216 cells and products in all, or for a tensor of more than 262,144 cells;
- if the program reads a number that comes from an input, such as with `x.max().item()`. With other inputs it would have been another one;
- if the program has a position as a Python number, as `cache[3]` for `cache[slot]`. That is [right for this number only](#when-a-number-is-in-the-program);
- if an input that is not whole numbers is compared with something, since it may be a mask, or if no rank names an input of the plan;
- if the run did not finish, or its result has another type (`int64` for `i32` is none), or as many cells in a shape that cuts an axis or has them in another order. With another number of cells it is `different`;
- if an exchange or a result can depend on the order of the cells of `topk(…, sorted=False)`, such as `v[:, 0]`;
- if two cells that a `topk`, a `max` or a `sort` puts in order are too close, or the same without `stable=True`, or a number is larger or smaller than its type has.

## When a number is in the program

A plan reads the row of a table or of a cache from an input, as `table[ids]`. A program can have the row as an `int`, as `table[start : start + 1]`.

For one run that is right, and with other `ids` it is not what the plan says. So this is never `matches`:

- **with the whole inputs, or `cells=True` in the recording,** the numbers of the run are compared. The answer is `different` if these give other cells, and else `unclear`, with "`y` is right for `ids = 3` only";
- **without them,** it is `unclear` if some number would be right and nothing else in the program reads `ids`. If something does, it can be called `different`, because the recording does not say that 3 was the right number.

Use the tensor in the program, `table[ids]`, and it can match for all numbers.

## When the recording has too little

- **A tensor that is older than the recording,** such as a table that the model made when it was built. [Make it again](record.md#what-to-look-out-for) while the `Recorder` is open.
- **Two axes of the same size,** if nothing says which is which. [Name them](names.md).
- **Exchanges that are not known,** such as `gather`, or a tensor that is [not contiguous](exchanges.md#tensors-that-are-not-contiguous).
- **A run that did not finish.** The line says with which error.
