# What an answer proves

[`plan.follow`](answers.md) reads the logs of a run. This page says how much you can rely on each of its answers.

## matches

Every rank computed its result as the plan says, with the communication of the plan. Three things can differ, and a note says so:

- an exchange can be [of another kind](other-exchanges.md#an-exchange-of-another-kind), such as an `all_gather` and a sum for an `all_reduce`;
- a sum or a gather can be done [in other steps](other-exchanges.md#other-steps-than-in-the-plan), such as once over all ranks and not level by level. That every rank ends with the same cells, and with each part of a sum once, is proven, and not tried with numbers;
- there can be a [`broadcast`](broadcast.md) of what every rank has in the plan anyway.

With any other communication that the plan does not have, the answer is `different` or `unclear`. Names and shapes are never used to guess: a tensor is a value of the plan only if the plan has the same operation on the same values.

## matches if

The same, on conditions:

- **The cells of the inputs.** The log does not show whether a rank cut the right piece of a weight. [`inputs=`](weights.md) compares them.
- **A function that stands for an instruction,** named with [`ops=`](function.md). Its inside is not compared, but it may not read, write or send anything besides its arguments. What goes in has to be what a line of the plan reads, with all cells of the axes that the instruction needs whole.

## different

This needs evidence: a cell of a result that differs, another shape, an exchange that the plan does not have or that is left out, or a wrong number that nothing later can make up for.

That the plan has no such operation is no evidence, because every formula can be written in other ways: `x[:, 0] * w[0] + x[:, 1] * w[1]` is `x @ w`.

A wrong number is a mistake for sure only in a `softmax`, a `silu`, an exchange or the result. Before a product nothing is said yet, because a factor can still come after it: `(x * 0.5) @ w * 2` is `x @ w`. So the line that is named can be some lines after the mistake.

## looks equal

Something is not understood, or not done as in the plan. But every result has the cells of the plan for [several sets of random inputs](cells.md). That is no proof. It misses an eps of 1e-12 that the run leaves out, and a bound that only rare inputs reach. It also says nothing about the communication.

## unclear

Something is not understood, or the plan has no such operation, and the result cannot be computed either. The answer names the operation. Your program can still be right: [Reasons for an unclear answer](unclear.md).

## What no answer shows

- **Wrong cells of an input,** if they were wrong before the log began and you do not give `inputs=`.
- **A kernel that computes something wrong.** The log has operations, and not their results.
- **What did not run:** other branches, other sizes, other numbers of ranks.
- **What the log does not have,** such as [operations of other threads](log.md).
- **Backward passes.** Only inference has been tried.
- **A mistake in the model.** Then a right program is `different`, or one with the same mistake `matches`. [Compare the model with the layer](model.md) first.
