# Write a model from a program

The package for [Python](../python.md) writes the text for you. Another program can write it too, one line for each step, or, in Rust, build a `File` and call `flatten`; all types are public.

- **Names** have only letters, digits and `_`, do not start with a digit, and are at most 128 characters. `layers.0.attn` is not possible. These words are taken: `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`.
- **Long formulas:** a line can have at most 96 operators and 32 brackets in brackets. Give the parts names. Expressions and calls together can be at most 250 deep, and calls 48.
- **Layers:** a loop in the program gives one call per layer. For one function for all layers, the program has to notice that they are equal, stack their weights (`Mlp over layer`) and write `repeat`.
- **Axes** need names. A program that knows only positions and sizes has to invent them, and has to see when an axis occurs twice in a value.
- **Weights** have to be declared, in `params` or as inputs of a function. A formula cannot create one. The order of the things in a file does not matter.
- **Problems** have a line and column in the generated text, so the program has to know which of its own lines wrote it.
