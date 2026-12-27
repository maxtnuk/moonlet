# Write your PyTorch layer as a model

`plan.follow` measures your code by a model of it. So first see that the model computes what the layer does on one device. [A PyTorch module](../examples/pytorch-module.md) shows how: it runs the model on the weights and an input of the undivided layer, and compares the result with that of the module.

If your module exists only cut for a rank, make it as rank 0 of 1, in a group of one process. Then it cuts nothing: save its `named_parameters()`, an input and the result. If the program makes random numbers, look whether they are the same with another number of ranks.

## How PyTorch looks as a model

This is the feed-forward layer of a Llama model, first as a part of the module:

```text
wide = F.silu(self.gate_proj(x)) * self.up_proj(x)
return self.down_proj(wide)
```

and as a model, in [`plan.py`](../../examples/llama-mlp/plan.py):

```python
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)
```

- **Weights are inputs,** like `x`. `nn.Linear` keeps its weight as {out, in}, so `gate` is `{ffn, hidden}`.
- **A bias** is an input of its own: `dot(x, w, over=hidden) + b`. A program that divides `hidden` has to add it after the `all_reduce`, or [it counts twice](../examples/bias-twice.md). If one rank adds it before, for all of them, that is right too, but the answer is `looks equal`.
- **`F.relu(x)`** is `maximum(x, 0)`, with `maximum` from `moonlet.ops`. A plan calls it `clamp_min`.
- **`dot(x, gate, over=hidden)`** multiplies and sums over `hidden`: a matrix product. `*` works on each number.
- **The sizes** in `Model` are those of the whole layer, not of the piece on one rank.
- **Copy the numbers of your code,** such as the `eps` of a norm: `rmsnorm(x, over=hidden, eps=1e-6) * w`, where `w: {hidden}` is its weight. Without `eps`, it is 1e-5.
- **Write it as your code computes it.** For `x @ (a + b)`, write `dot(x, a + b, over=hidden)`, and not two products. Then `plan.follow` says `matches`, and otherwise at best `looks equal`.

[All operations](../models/operations.md) are on one page, and the weights of many layers can be [one group](../models/groups.md). What is not there is written as a formula: [`F.gelu`](../models/operations.md#not-in-the-list), [`F.layer_norm` and `mean`](../models/operations.md#a-mean-and-a-layer-norm). For a longer module there is [a skill](../../skills/pytorch-to-moonlet/SKILL.md), for an agent or for you: PyTorch and the same as a model in pairs, and a script that compares both on random numbers.

**A mistake in the model** makes a right program `different`. If the program has the same mistake, it `matches`. That is why [the comparison](../examples/pytorch-module.md#is-it-really-the-same) comes first.

Next: divide it. For one axis, the devices and the placement are as in [the example](../pytorch.md#what-you-write); for attention, see [Tensor parallel attention, as PyTorch divides it](attention.md). Then [record a run](record.md).
