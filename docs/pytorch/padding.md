# Pieces of several sizes

Five tokens on two ranks: one has 3 of them and the other 2. The plan pads them, `tok:5▹6/chip`, and your program can do that or not. `plan.follow` accepts 3 and 2 cells, or 3 and 3 with zeros at the end.

An input can be such a piece too, with 3 and 2 rows or with 3 and 3, if the plan pads it in the `load`: `load W ← ext → W : {h:49▹50/chip, c:3} f32`. A weight of 49 rows on two ranks has 25 and 24. Such a piece is known as some rows of the whole value, and what is done to every row alike is followed as for any other tensor.

- **Is it 0?** Of the padding it is known whether it is 0. A gather does not need that if the padding is cut off later. A sum over the rows does, and so does a matrix product over them, in both operands: after `exp` a program has to set it to 0 again, with `masked_fill`.
- **What is communicated** can have the padding or not: 2 rows that the chips of a node add up, or whose columns they gather, are the 3 of the plan, if all of them have the same rows.
- **Angles and masks.** A rank can make the angles and the causal mask of its own tokens only, and these are found by their numbers.
- **Keys and values** can be gathered and keep their padding, if the mask hides it from every query and it is 0 in the values.
- **A result** can have the padding or not; if it does, the padded cells must be 0.
- **Anything else,** such as rows that are written into a larger tensor and added up, is computed [cell by cell](cells.md), and is at best `looks equal`.
