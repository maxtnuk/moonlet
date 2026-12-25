# When `plan.same` says `same`

[`plan.same`](model.md) compares expressions and not numbers. A plan can be written in another way than its model and still be `same`. This page says in which ways.

## Moved pieces

What only moves pieces is left out: `all_reduce`, `switch_reduce`, `all_gather`, `all_to_all`, `send`, `copy`, `pad` and `trim`. In a plan that keeps the [rules](../../SPEC.md#3-rules), the type of a value says which whole value its pieces make. So what is left is a program for one device, and every value in it has to be the same expression as in the model.

## Parts of an axis

A plan can cut `x` along `tok`, do the same with every part, and join the results.

- **Every entry has to be computed by itself.** That is so if the definition of the instruction says that devices may divide the axis.
- **If a `matmul` or a `sum` adds up the axis,** the results of all parts have to be added, each once.
- **Not known** are a `softmax` over `tok` in a part, a position that is counted in it, and an `rmsnorm_apply`, which divides by the size of the axis.
- **If the devices divide the axis too,** the plan can take it apart with `unflatten`, cut one of the new axes, and put them together again with `flatten`.
- **If the model renames the axis,** the plan can do that with every part. The other axes need the names that they have in the model.

The other way round, a model in parts and a plan of the whole, is not seen.

## Loops

Loops are written out first.

- **A loop over the pieces of a value,** or over the parts of a sum, is read as if it took all pieces at once: `silu x[tok/i, h]`. It must not carry a value.
- **A loop can count its rounds** and read entry `n` of a table in each: `lookup x[tok, h], n[] axis=tok`. The numbers are followed from the lines that make them. So a loop that begins at 1, counts by 2 or has a round less does not give the values of the model.
- **It can give the values of all rounds as one tensor:** `mul one[tok/l], y[h] → y.l : {tok:8/l, h:4}`, where `one` is 1 everywhere. One entry of that tensor is the value of its round. This is what a `repeat` over tokens computes.
- **Any other loop that makes pieces** is `unclear`, such as one that also carries a value, or reads another entry of an input in every round.

## Another expression

`(a + b) + c` and `a + (b + c)` are two expressions, and can still give the same. So the answer is `different` only if that is certain:

- one side does not read an input that the other needs;
- the only difference is another input, or another `eps` or axis in the same instruction;
- the result has another form, such as its axes in another order.

An input counts as needed only if the result was seen to change with it, in a small computation with one number for each tensor. It can cancel out, as `x` does in `(x + y) - x`.

Everything else is `unclear`, with the first line that the model does not have. For an instruction that does the work of several, such as `attention`, there is [`--assume`](model.md#instructions-of-your-own).
