# Use numbers in a formula

| Python | Text |
|---|---|
| `x * 0.5` | `x * 0.5` |
| `maximum(x, 0)` | `maximum(x, 0)` |
| `x * scale`, with the [setting](layers.md#settings) `scale: float` | `x * 0.5`: the number that `build` got |
| | `x / sqrt(size(hd))` |

In Python, a size is a number that you give to `build`, and arithmetic with settings is done there. The rest of this page is about the text, which can also compute with sizes.

A number is one that is written (`2`, `0.5`, `1e-5`, `inf`), the size of an axis (`size(hd)`), `sqrt(…)` of a number, or what `*`, `/`, `+` and `-` make of two of them. It stands next to a value and one of these four signs, or with a value in `maximum` and `minimum`.

- **It is computed when the file is read**, as an `f64`. The flat program has only the result: `x / sqrt(size(hd))` with `hd:4` is `x ⊙ 0.5`. So `x / 3` is `x` times the `f64` that is nearest to 1/3.
- **`size(hd)` is the whole size**, also if `hd` is divided over devices. An axis whose size is [known only when the program starts](../python.md#a-size-that-is-left-open) has none.
- **A function of the file** that is called `size` or `sqrt` comes first. The same goes for `position` and the operations.
- **`inf` and `-inf`** can be added to a value, and stand in `maximum` and `minimum`: `minimum(x, -inf)` is −∞ everywhere, but for NaN. A value cannot be multiplied by them. Where a value is called `inf`, that name is the value.
- **Whole numbers** cannot be divided, be infinite, have a factor such as `0.5`, or a root. Convert them first.
