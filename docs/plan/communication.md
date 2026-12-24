# Kinds of communication

Which devices have what before a line communicates, and what do they have after it? Each kind has a page with a small plan to play with:

| Instruction | Before | After | In a compiled plan because of |
|---|---|---|---|
| [`all_reduce`](communication/all-reduce.md) | each device has a part of a sum | all have the whole sum | a line that divides an axis which is summed over |
| [`all_gather`](communication/all-gather.md) | each has a piece | all have all pieces | a line that divides an axis of the result, or one that somebody needs whole |
| [`all_to_all`](communication/all-to-all.md) | each has a piece along one axis | each has a piece along another axis | a line that [divides a value again](../placements/again.md): `a → chip: h` |
| [`send`](communication/send.md) | one has a value | another one has a copy | a line that gives layers to a level: `node: layer` |
| [`broadcast`](communication/broadcast.md) | one has a value | all have it | nothing, it is only in plans that you write |
| [`scatter`](communication/scatter.md) | one has all of a value | each has a piece | nothing, it is only in plans that you write |

`switch_reduce` is an `all_reduce` in which the switch between the devices adds, and not the devices. A kind that is missing here can be [added in Rust](../extending/communication.md).

The pages show the order of the lines. How long they take [depends on the speeds](../cost.md).
