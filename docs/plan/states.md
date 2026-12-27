# A piece, a part of a sum, or the whole

Two chips can both have a value, and still something can be missing. This is the result `[13, 16]` in three states:

![The answer is 13 and 16. With a piece, chip 0 has only 13 and chip 1 only 16, and all_gather joins them. With a part of a sum, chip 0 has 3 and 4 and chip 1 has 10 and 12, and all_reduce adds them. With the whole value, nothing is missing.](../images/states.svg)

| What is missing | What completes it | What it is called | In a plan's page |
|---|---|---|---|
| cells: the other chip has them | `all_gather` joins | **a piece** | a filled part, *shape 4 of 8 × 4* |
| the rest of every number: the other chip has it | `all_reduce` adds | **a part of a sum** | striped sheets, *value 1 of 2 parts* |
| nothing | | **whole** | all is filled, *shape 8 × 4* |

**A part of a sum has all of its cells filled, and still no number in it is final.** PyTorch's `DTensor` calls this state `Partial`.

The numbers are those of a product, `[1, 2]` times the rows `[3, 4]` and `[5, 6]`. Each chip has one number and one row: chip 0 computes 1 × `[3, 4]` = `[3, 4]`, and chip 1 computes 2 × `[5, 6]` = `[10, 12]`. The sum is `[13, 16]`.

## From one state to another

Only communication completes a value. The other way needs none: a chip that has the whole value just keeps its piece.

If a chip has nothing of a value that another node has, a `send` copies it. That is only in plans that [put layers on different nodes](../placements/pipeline.md).

The model of [Getting started](../getting-started.md) with `hidden` divided, `{"chip": "hidden"}`, has both exchanges:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py .
sed 's/"chip": "ffn"/"chip": "hidden"/; s/mlp.html/states.html/' small_mlp.py > states.py
python states.py | tail -n 1 | diff - <(echo "(8, 4) True")
-->

<!-- page: states.html at step 2 -->

- **step 1**: the first product sums over the divided axis, and makes a part of `wide_dot`: *value 1 of 2 parts*.
- **step 2**: an `all_reduce` adds the parts: *value complete*.
- **step 4**: the second product makes `mlp`, on each chip a piece: *shape 8 × 2 of 4*.
- **step 5**: an `all_gather` joins the pieces: *shape 8 × 4*.

The page has one name for all states of a value. In the text of the plan each has its own, such as `mlp.s` and `mlp`: a click on a value shows it, and which chip has what.

## Why this matters

A part of a sum has the same shape as the whole value. A program in PyTorch does not notice the difference: a forgotten `all_reduce` gives no error, only wrong numbers. In a plan, every value has its state written next to it, and Moonlet refuses a step that does not fit.

With several levels of devices, a value [has a state for each](../placements/levels.md#two-states-at-once). [How a state is written](../files/plan.md#the-state-of-a-value) is on the page about the text of a plan.
