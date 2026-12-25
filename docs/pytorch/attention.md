# Tensor parallel attention, as PyTorch divides it

Attention is usually divided by heads. Which lines the placement needs depends on the axes of the weights.

If the weights have an axis for the heads, `wq : {d, head, hd}`, one line is enough:

```text
chip: head
```

Mostly they have the heads and the cells of a head in one axis, as `nn.Linear` does: `wq : {qs, d}`, `wk : {ks, d}` and `wv : {vs, d}`. The model takes `qs` apart into `head` and `hd`. Then no input has the axis `head`, and three lines divide the heads:

```text
chip: qs
chip: ks
chip: vs
```

**The number of heads must be a multiple of the number of chips.** If it is not, `moonlet compile` stops and says so.

**In the log,** a weight like this has one dimension where a model with `head` and `hd` has two. Say so with [`names`](names.md): `"q_proj.weight": "q[head·hd, hidden]"`.

All lines that a placement can have are on [one page](../placements/lines.md). An example with several ways to divide it, from the model to the cost, is [`examples/linear-attention`](../../examples/linear-attention/README.md).

Next: [Record a run](record.md).
