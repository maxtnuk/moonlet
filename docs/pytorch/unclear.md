# Reasons for an unclear answer

`plan.follow` met something that it does not know, and could not compute the result either. That is no mistake of your program for sure. The line below the answer names the first such place.

First try what is in [Read the answer of a comparison](answers.md#after-looks-equal-or-unclear).

## When the result cannot be computed

If a step is not known, small tensors with random inputs are computed on both sides, [cell by cell](cells.md). The answer still stays `unclear`

- if no cell differs, but some of the random inputs give no number, such as the root of a negative one. Only the set in which all inputs are negative may do that;
- if rounding could hide more than a thousandth of the largest cell, as in `bf16`, or in `f32` after several norms and a `softmax`. Then the answer says so: compare the same code in `f64`, or with smaller sizes such as 8 for `hidden`;
- after more than 16,777,216 cells and products in all, or for a tensor of more than 262,144 cells;
- if the program reads a number that comes from an input, such as with `x.max().item()`. With other inputs it would have been another one;
- if an input that is not whole numbers is compared with something, since it may be a mask, or if no rank names an input of the plan;
- if the run did not finish, or its result has another type (`int64` for `i32` is none), or as many cells in a shape that cuts an axis or has them in another order. With another number of cells it is `different`;
- if two cells that a `topk` or a `max` chooses from are too close, or a number is larger or smaller than its type has.

## When the log has too little

- **A tensor that is older than the log,** such as a table that the model made when it was built. [Make it again](record.md#what-to-look-out-for) while the log is open.
- **Two axes of the same size,** if nothing says which is which. [Name them](names.md).
- **Exchanges that are not known,** such as `gather`, or a tensor that is [not contiguous](exchanges.md#tensors-that-are-not-contiguous).
- **A run that did not finish.** The line says with which error.
