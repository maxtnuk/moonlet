# Compare two plans by running them

`moonlet same` with two plans runs a reference and a changed one with the same inputs and compares the results. If you have the model, [compare each with that](../comparing.md) instead, which is a proof. Here `ffn` is split instead of `hidden`:

```console
$ moonlet same examples/matmul-2-chips.system.moonlet examples/matmul-2-chips-ffn.system.moonlet --random 1
seed 1: looks equal
  largest difference 2.220446049250313e-16 at y[tok 7, ffn 5]: reference -1.8010417515160855, changed -1.8010417515160853; allowed 1.8845053754115683e-10
{"result": "looks equal", "why": null, "value": "y", "largest_difference": 2.220446049250313e-16, "at": {"seed": 1, "cell": {"tok": 7, "ffn": 5}, "reference": -1.8010417515160855, "changed": -1.8010417515160853}, "allowed": 1.8845053754115683e-10, "same_bits": false, "hidden_cells": 0, "first_different": null, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

<!-- run: moonlet show examples/matmul-2-chips.system.moonlet examples/matmul-2-chips-ffn.system.moonlet --html matmuls.html 2>&1 | diff - <(printf '%s\n' 'matmuls.html: open it in a browser') -->

<!-- page: matmuls.html at step 1 -->

- **step 1**: `chip:m1` makes a part of every cell of the result in the first plan, and all of half of the cells in the second one.
- **step 2**: so `nvswitch:ar1` has to add in the first plan, and `nvswitch:ag1` only joins in the second one. The cells are added in another order, so the last digits can differ, as above.

The last line has the same as JSON. The answer is `looks equal` and not `same`, because it is about these inputs only. [How large a difference may be](same.md#the-answer-for-two-plans) depends on the element types.

[`two-products-wrong.system.moonlet`](../../examples/two-products-wrong.system.moonlet) multiplies the wrong one of two values with the same type. All its types are right, so `check` finds no violation. `same` does find it, and names the first value that differs:

<!-- run: moonlet check examples/two-products-wrong.system.moonlet | sed '$d' -->
```console
examples/two-products-wrong.system.moonlet: 9 instructions, 0 violations, 1 note
  note RT1  nvswitch:ar1 (line 11): `u` is neither read nor returned (SPEC-PROVISIONAL 6.2)
```

This is what `moonlet same` says of it and the right plan, with `--random 1`:

<!-- run: moonlet same examples/two-products.system.moonlet examples/two-products-wrong.system.moonlet --random 1 | sed '$d' -->
```console
seed 1: different
  largest difference 3.5984578321582275 at y[tok 7, c 3]: reference 2.371087853219664, changed -1.2273699789385633; allowed 2.371087853219664e-10
first value of the same name that differs: y, made by chip:m3 in the reference and chip:m3 in the changed file
  largest difference 3.5984578321582275 at y[tok 7, c 3]; allowed 2.371087853219664e-10
  compared by name: 8 values besides the result; the same name is taken to mean the same value
```

[Mistakes that people reported](../../examples/reported-bugs/README.md) in other projects, written as small files: some are found by `check`, one only by running, and one by neither.

- **Give several seeds,** `--random 1,2,3`, or inputs of your own with `--inputs <folder>`. Random cells are between −1 and 1. In a wide model, the numbers before a `softmax` can then be so large that it only picks one cell, and a mistake there can be hidden. Use inputs of the usual size for such a model.
- **`nothing proven` and `not compared`** are no success: [what they mean](same.md#the-answer-for-two-plans).

What two placements send, and how much memory they need, is another question: [Compare placements](../plan/compare.md#what-they-send).

[`moonlet same`](same.md) defines the tolerance and the JSON.
