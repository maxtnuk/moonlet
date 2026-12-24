# What a model function cannot do

- **Stop inside of a model.** The devices run the compiled program, not your functions, so there are no breakpoints and no `print` in them. Look at the text instead.
- **Conditions on tensors.** `if x > 0` is an error, and so is a loop whose length depends on a tensor.
- **Training.** There are no gradients, losses or optimizers.
- **Most of Python.** A model function has assignments to names, calls, `+`, `-`, `*` and `/`, `return`, `if`, and `for`. Everything else is refused, also in a branch that is not taken: `while`, `+=`, `with`, lambdas, methods, comprehensions, and calls of other Python functions.

## What to know

- **Source is needed.** Functions typed into the Python prompt, made with `exec`, or written as a lambda are refused. If a file has changed since it was imported, that is an error too.
- **Decorators:** what counts is the function that comes out. If it is a wrapper, it is refused. `op` is the only one that means something here, and has to stand alone.
- **From outside of a function**, only what cannot change may be used: numbers, texts, tuples, enums, frozen dataclasses, functions and modules. The same goes for defaults. Pass everything else as an argument.
- **Imports are statements at the top of a file.** What comes from `importlib.import_module`, `__import__` or a module made by a program is refused in a model, so that the file always says what the model is made of.
- **Settings are read once**, in `build`. Changing them later does not change the text. The same code and settings always give the same text.
- **Equal names** in two files get a number in the text: `mlp`, `mlp_2`. A function called like an operation gets a `_`: your own `softmax` is `softmax_`.
- **Two axes of a function have to be two axes in a call.** `f(x, x)` is refused for `def f[a, b](x: {a}, y: {b})`. Rename one of them first.
- **Some names are taken:** `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`. The functions `convert`, `unflatten`, `flatten`, `cut`, `join` and `rename` can still be called.
