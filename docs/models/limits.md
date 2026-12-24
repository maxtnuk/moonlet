# What a model cannot do

- **A number divided by a value**, as in `1 / x`, the logarithm of a number, and tables of numbers. A table that no formula makes has to be an input. Cosines of positions are `cos(outer(…))`.
- **Training.** There are no gradients, losses or optimizers.
- **Convolution without copies.** A `window` of 3 × 3 is 9 times as large as its value, and is written out. If the axis is divided, every device gets all windows, through an `all_reduce` of them.
- **Shapes from data**, conditions, loops other than `repeat`, and random numbers.
- **Reshaping in general.** `unflatten` and `flatten` always say which axis goes where. `cut` and `join` need the sizes when the model is compiled: an axis with only an upper bound cannot be cut or joined.
- **Other files.** A model is one file. Reuse is meant to happen in the program that writes it.
- Operations that are not in the [table](operations.md). The list is [`src/syntax/ops.rs`](../../crates/frontend/logical/src/syntax/ops.rs).
- If layers are written out, an input can be divided along one axis, so not for each layer of three `repeat`s in each other.
