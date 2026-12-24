# Names of the results

A single value that is returned has the name of the function, here `mlp`, whatever the model calls it and however it is divided. So results of two placements can be compared, and `moonlet run` writes a file of the same name. In Python, `run` returns the results in the order of `return`, and these names are for a placement, such as `"kc.new.kv"`, and for a plan.

- If the function returns several values, `return y, k`, each has the name that a line of this function gives it. If a later line gives the name to something else, it does not count. So `return x + y, k` is refused: write `z = x + y` first.
- In layers, only the last one gives this name. The others give `<function of the layer>@0`, `@1` and so on.
- If another value of the model has the name of a result, it takes one that a result had.
- The names of inputs stay. A result with the name of an input has `.new` after it: next to an input `kc`, `return y, kc` gives `kc.new`, and next to an input with the name of the function a single result is `mlp.new`.
- If an input is returned, also through layers that give back what they get, the result has its name. Such an input cannot be divided: the whole value would need a second name.
