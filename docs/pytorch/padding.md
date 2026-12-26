# Pieces of several sizes

Five tokens on two ranks: rank 0 has 3 of them, and rank 1 has 2. This function doubles them, and gathers all five on both ranks:

```text
def double(x):
    y = F.pad(x * 2, (0, 0, 0, 3 - len(x)))  # rank 1 adds a row of zeros
    parts = [torch.empty_like(y) for _ in range(2)]
    dist.all_gather(parts, y)
    return torch.cat(parts)[:5]  # and the row is cut off again
```

The plan of [Divide a size that does not come out even](../placements/uneven.md) does the same, and `plan.follow` says `matches`. In the plan, the chips have `tok:5▹6/chip`: 5 rows, padded to 6. Your program can pad or not, and at another place than the plan: a rank can have 3 and 2 rows, or 3 and 3 with zeros at the end.

## Weights and inputs

An input can be such a piece too, with or without the padding. A weight of 49 rows on two ranks has 25 and 24. The plan pads it in the `load`: `load W ← ext → W : {h:49▹50/chip, c:3} f32`.

## What has to be 0

`plan.follow` keeps track of whether the added rows are still 0:

- **A gather** does not need it, if they are cut off later.
- **A sum over the rows** does, and so does a matrix product over them, in both operands. `exp` makes 1 of 0, so after it a program has to set them to 0 again, with `masked_fill`.
- **A result** can have the added rows or not. If it does, they must be 0.
- **Keys and values** can be gathered and keep them, if the mask hides them from every query and they are 0 in the values.

## What else is followed

- **An `all_reduce` or `all_gather` along another axis** can leave the added rows out: rank 1 then sends 2 rows where the plan sends 3. All ranks of the group need the same rows.
- **Angles and masks.** A rank can make the angles and the causal mask of its own tokens only. They are recognised by their numbers.
- **Anything else,** such as rows that are written into a larger tensor and added up, is computed [cell by cell](cells.md), and is at best `looks equal`.
