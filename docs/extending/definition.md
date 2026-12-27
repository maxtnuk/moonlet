# Definition of an instruction

> **Provisional:** the line that defines an instruction [may change or go away](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines).

An `op` line says what happens to the axes of an instruction, and not what is computed. So `moonlet check` can check an instruction that nothing here can compute. (A model that only needs a convolution can use [`window`](../models/windows.md).) This is a convolution of images `x` with filters `f` ([`conv-2-chips.system.moonlet`](../../examples/conv-2-chips.system.moonlet)):

```
op conv x{*, in, h, w}, f{in, out, a, b} → {*, out, oh, ow} keep out, sum in, whole h, whole w, whole a, whole b, oh ≤ h, ow ≤ w
```

```console
$ moonlet check examples/conv-2-chips.system.moonlet
examples/conv-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

| Split axis | Is it allowed? |
|---|---|
| the images (`*`), or the filters, `out` | yes, and the result is split the same way |
| the channels, `in` | yes, and the result is a partial sum, so an `all_reduce` follows, as in this file |
| the rows, `h` | no: `conv: axis row must exist and be neither split nor padded` |

An operand can be a partial sum only if the definition says `linear`. `linear x, linear f` at the end of the line above would allow it for either of the two: with parts of the sum `x`, a convolution gives parts of the sum of the results. An addition says `linear (a, b)`, because both must be partial sums. `moonlet_runtime::check_rules` tests this too.

The [standard instructions](../../SPEC.md#33-compute-instructions-input-state--output-state) such as `matmul` and `softmax` are written in the same way, and checked with the same rules, OP1 and OP2. What a definition cannot say:

- **Neighbours.** A device with some of the rows would need a few rows of the next one. There is no rule for that, so `h` is whole.
- **Exact sizes.** `oh ≤ h` only says that the result is not larger. 8 rows and a filter of 3 give 6, but 7 is accepted too.
- **The order of the axes.** The result has the axes of `x`, then the new ones of `f`, however the definition lists them. A new axis is where the old one was.
- **Whether it is true.** The rules are a claim of whoever writes them. `check_rules` tests them if there is an implementation ([how](instruction.md)).
