# Larger models

[Write a model](../models.md) has one function with a few products. These pages have what larger models need besides. They begin with Python where there is a way, and show the text that comes out:

| You want to | Read |
|---|---|
| write an attention layer | [Attention, divided by heads](../examples/attention.md) |
| repeat a layer | [Repeat a layer](../models/layers.md) |
| keep a state from one token to the next | [Keep a state from token to token](../models/tokens.md) |
| write a convolution, or pooling | [Write a convolution or a pooling](../models/windows.md) |
| multiply by a number, or by the size of an axis | [Use numbers in a formula](../models/numbers.md) |
| write `bf16`, or a mix of types | [Choose element types](../models/types.md) |
| leave the number of tokens open | [Leave a size open](../python.md#a-size-that-is-left-open) |
| have the axes of the result in a certain order | [Choose the order of the axes of a result](../python.md#the-order-of-the-axes-of-a-result) |
| use an operation that is not here | [Use an operation of your own](../models/own-operations.md) |
| write the text from a program | [Write a model from a program](../files/model.md#write-it-from-a-program), or the package for [Python](../python.md) |
| find a mistake | [Mistakes in a model](../models/mistakes.md) |
| know what is not possible | [Limits of a model](../models/limits.md) |

## Weights in a group

Larger models have too many weights to list them in every function. In Python, a class with `Params` [gives a group of them a name](../python.md). In the text this is `params`, and `dim` has the sizes for the whole file.

A plan has no groups. There, the weight `gate` in the group `p` is `p_gate`; to run it from Python, `p.gate` is right too. `flat()` shows the model with these names, one computation in each line:

```console
$ cd crates/frontend/python/examples && python -c "
> from mlp import mlp
> from moonlet.model import build
> print(build(mlp, {'tok': 8, 'hidden': 4, 'ffn': 16}).flat(), end='')"
mlp(x : {tok:8, hidden:4} f32,
    p_gate : {hidden:4, ffn:16} f32,
    p_up : {hidden:4, ffn:16} f32,
    p_down : {ffn:16, hidden:4} f32):
  h_gate = x ·[hidden] p_gate
  h_silu = silu(h_gate)
  h_up = x ·[hidden] p_up
  h = h_silu ⊙ h_up
  mlp = h ·[ffn] p_down
  return mlp
```

The names of the values come from the text around them, so they stay when you add a line elsewhere.

## From PyTorch

To translate a PyTorch module there is [the skill `pytorch-to-moonlet`](../../skills/pytorch-to-moonlet/SKILL.md).

Larger texts to read: [Llama 3](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with positions, layers and an MLP; [two kinds of layers](../../crates/frontend/logical/examples/mixed-layers.logical.moonlet); [the same function with another axis](../../crates/frontend/logical/examples/mlp-twice.logical.moonlet); [mixture of experts](../../crates/frontend/logical/examples/moe.logical.moonlet); [a cache](../../crates/frontend/logical/examples/decode.logical.moonlet).
