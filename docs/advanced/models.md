# Larger models

[Write a model](../models.md) has one function with a few products. These pages have what larger models need besides. They begin with Python where there is a way, and show the text that comes out:

| You want to | Read |
|---|---|
| write an attention layer | [Attention, divided by heads](../examples/attention.md) |
| give many weights one name | [Put weights in a group](../models/groups.md) |
| repeat a layer, or choose with a setting | [Repeat a layer](../models/layers.md) |
| begin with a Transformer that is ready | [Layers that are ready](../models/layers.md#layers-that-are-ready) |
| run it with the weights of all layers | [Give each layer its weights](../models/layer-weights.md) |
| keep a state from one token to the next | [Keep a state from token to token](../models/tokens.md) |
| write a convolution, or pooling | [Write a convolution or a pooling](../models/windows.md) |
| multiply by a number, or by the size of an axis | [Use numbers in a formula](../models/numbers.md) |
| write `bf16`, or a mix of types | [Choose element types](../models/types.md) |
| leave the number of tokens open | [Leave a size open](../models/open-sizes.md) |
| have the axes of the result in a certain order | [Choose the order of the axes of a result](../models/result-order.md) |
| use an operation that is not here | [Use an operation of your own](../models/own-operations.md) |
| write the text from a program | [Write a model from a program](../files/model.md#write-it-from-a-program), or the package for [Python](../models/groups.md) |
| find a mistake, or use a type checker | [Mistakes in a model](../models/mistakes.md) |
| know what is not possible | [Limits of a model](../models/limits.md) |

## From PyTorch

To translate a PyTorch module there is [the skill `pytorch-to-moonlet`](../../skills/pytorch-to-moonlet/SKILL.md).

Larger texts to read: [Llama 3](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with positions, layers and an MLP; [two kinds of layers](../../crates/frontend/logical/examples/mixed-layers.logical.moonlet); [the same function with another axis](../../crates/frontend/logical/examples/mlp-twice.logical.moonlet); [mixture of experts](../../crates/frontend/logical/examples/moe.logical.moonlet); [a cache](../../crates/frontend/logical/examples/decode.logical.moonlet).
