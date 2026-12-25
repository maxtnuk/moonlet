# All lines of a placement

## In Python

Each line is an entry of the dictionary: what stands before the colon is the key. `{"node,chip": "ffn"}` is `node,chip: ffn`. A line without a colon is cut after its arrow, `{"k ->": "whole"}`, and several lines for one level are a list, `{"chip": ["head", "ffn"]}`.

A placement does not change. `p | {"chip": "tok"}` is a new one with another line for that key, and an empty list takes the lines of a key away. `p.on(cluster)` has the same lines on other devices.

## The lines

In a file, the lines stand after `place mlp on G:`:

| Line | Meaning |
|---|---|
| `chip: ffn` | Every chip of a node has a piece of `ffn`, in all values that have this axis. |
| `node,chip: ffn` | One piece for each chip of all nodes. The outer level comes first, and counts most: node 0 has the first half. |
| `chip: (kv · g)` | The chips are divided among two axes. `kv` gets the outer part, and as many pieces as it has entries; `g` gets the devices that are left. The two parts cannot be equally large, as for 4 = 2 × 2: write [two levels](levels.md) of 2, and a sum over both is then added in two steps. |
| `chip: (hidden:2 · ffn)` | The same, with a number of pieces. |
| `chip: layers.up.ffn, head.vocab` | Only these inputs are divided. |
| `node: layer` | `layer` is an axis of `repeat`: each node computes a block of layers. The blocks differ by at most one layer. |
| `node: layer (12·10·10)` | The same, with the sizes of the blocks. |
| `ffn → (chip·node)` | Changes which level counts most when the pieces are numbered. If the axis has several parts of a level, they stay together. |
| `k, attention.v → whole` | These values are gathered after they are made, so every chip has all of them. |
| `k → chip: whole` | The same over the chips only. What the nodes divide stays. |
| `time: tok:8` | Every device computes `tok` in 8 pieces, [one after the other](in-pieces.md). |
| `time: tok:32 ahead=2` | The same, and with `--loops` two more pieces can begin [before one is over](loops.md#rounds-that-overlap). `ahead=0` says that none are to, and there is no warning about it. |
| `a → chip: h` | After `a` is made, it is divided along `h` over the chips, and not along what the chips divided before. |

- What no line names is not divided. If a level is in no line, all its devices compute the same. `#` starts a comment. You can type `->` for `→`, and `*` for `·`.
- **Each axis has a line of its own**, also over the same level. A list with commas is only for axes of single inputs, such as `layers.up.ffn`.
- Two axes of one value cannot be divided over the same devices. Divide the devices among them: `chip: (ffn · hidden)`.
- **Every axis of the function that is placed needs a size**, also one that is not divided. Only a new axis, which an operation of the function makes, has it from there. Functions of the file that are not placed can leave sizes out.
- Every group of a level must have the same number of devices.

## Names of the results

A single value that is returned has the name of the function, here `mlp`, whatever the model calls it and however it is divided. So results of two placements can be compared, and `moonlet run` writes a file of the same name. In Python, `run` returns the results in the order of `return`, and these names are for a placement, such as `"kc.new.kv"`, and for a plan.

- If the function returns several values, `return y, k`, each has the name that a line of this function gives it. If a later line gives the name to something else, it does not count. So `return x + y, k` is refused: write `z = x + y` first.
- In layers, only the last one gives this name. The others give `<function of the layer>@0`, `@1` and so on.
- If another value of the model has the name of a result, it takes one that a result had.
- The names of inputs stay. A result with the name of an input has `.new` after it: next to an input `kc`, `return y, kc` gives `kc.new`, and next to an input with the name of the function a single result is `mlp.new`.
- If an input is returned, also through layers that give back what they get, the result has its name. Such an input cannot be divided: the whole value would need a second name.
