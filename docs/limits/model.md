# Limits of a model

These cannot be written in a model:

- **The logarithm of a number,** as `log(2)`: `log` is for tensors. Compute it before, and give it as a setting.
- **Tables of numbers.** A table that no formula makes has to be an input. Cosines of positions are `cos(outer(…))`.
- **Training.** There are no backward passes, gradients, losses or optimizers.
- **Convolution without copies.** A `window` of 3 × 3 is 9 times as large as its value, and is written out. If the axis is divided, every device gets all windows, through an `all_reduce` of them.
- **Shapes from data**, conditions on tensors, loops whose length depends on one, and random numbers. `if x > 0` is an error.
- **Reshaping in general.** `unflatten` and `flatten` always say which axis goes where. An axis with only an upper bound [can do less](#a-size-that-is-left-open).
- **Operations** that are not in the [table](../models/operations.md). The list is [`src/syntax/ops.rs`](../../crates/frontend/logical/src/syntax/ops.rs).
- **Dividing each of three `repeat`s in each other,** if the layers are written out: an input can be divided along one axis only.

## A size that is left open

An axis with [only an upper bound](../models/open-sizes.md) has these limits:

- **Weights in a group** cannot have such an axis, because they are the same in every run. Neither can it be the axis of repeated layers.
- **It cannot be** taken apart, put together with others, cut, joined, or read at one entry. Of [windows](../models/windows.md), only those that end at each entry can go along it.
- **It works in** `start`, `moonlet run` and `build`, but not yet in `run --times`, in [`moonlet same` for two plans](../commands/same-plans.md) and in `plan.follow`.

## In Python

- **Stop inside of a model.** The devices run the compiled program, not your functions, so there are no breakpoints and no `print` in them. Look at the `text` of the model instead.
- **Most of Python.** A model function has assignments to names, calls, `+`, `-`, `*` and `/`, `return`, `if`, and `for`. Everything else is refused, also in a branch that is not taken: `while`, `+=`, `with`, lambdas, methods, comprehensions, and calls of other Python functions.
- **Source is needed.** Functions typed into the Python prompt, made with `exec`, or written as a lambda are refused. If a file has changed since it was imported, that is an error too.
- **Decorators:** what counts is the function that comes out. If it is a wrapper, it is refused. `op` is the only one that means something here, and has to stand alone.
- **From outside of a function**, only what cannot change may be used: numbers, texts, tuples, enums, frozen dataclasses, functions and modules. The same goes for defaults. Pass everything else as an argument.
- **Imports are statements at the top of a file.** What comes from `importlib.import_module`, `__import__` or a module made by a program is refused in a model, so that the file always says what the model is made of.
- **Settings are read once**, in `build`. Changing them later does not change the text. The same code and settings always give the same text.
- **Equal names** in two files get a number in the text: `mlp`, `mlp_2`. A function called like an operation gets a `_`: your own `softmax` is `softmax_`.
- **Two axes of a function have to be two axes in a call.** `f(x, x)` is refused for `def f[a, b](x: {a}, y: {b})`. Rename one of them first.
- **Some names are taken,** such as `over` and `where`: [all of them](../files/model.md#write-it-from-a-program). The functions `convert`, `unflatten`, `flatten`, `cut`, `join` and `rename` can still be called.

## In the text

- **One file** has the whole model. Reuse is meant to happen in Python, or in another program that writes it.
