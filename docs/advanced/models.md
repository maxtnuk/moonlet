# Larger models

[Write a model](../models.md) has one function with a few products. These pages have what larger models need besides:

| You want to | Read |
|---|---|
| write an attention layer | [Write an attention layer](../models/attention.md) |
| repeat a layer | [Repeat a layer](../models/layers.md) |
| keep a state from one token to the next | [Keep a state from token to token](../models/tokens.md) |
| write a convolution, or pooling | [Write a convolution or a pooling](../models/windows.md) |
| multiply by a number, or by the size of an axis | [Use numbers in a formula](../models/numbers.md) |
| write `bf16`, or a mix of types | [Choose element types](../models/types.md) |
| leave the number of tokens open | [Leave a size open](../models/open-sizes.md) |
| have the axes of the result in a certain order | [Choose the order of the axes of a result](../models/result-order.md) |
| use an operation that is not here | [Use an operation of your own](../models/own-operations.md) |
| write the text from a program | [Write a model from a program](../models/generated.md), or the package for [Python](../python.md) |
| find a mistake | [Check a model](../models/mistakes.md) |
| know what is not possible | [Limits of a model](../models/limits.md) |

To translate a PyTorch module there is [the skill `pytorch-to-moonlet`](../../skills/pytorch-to-moonlet/SKILL.md).

More examples: [Llama 3](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with positions, layers and an MLP; [two kinds of layers](../../crates/frontend/logical/examples/mixed-layers.logical.moonlet); [the same function with another axis](../../crates/frontend/logical/examples/mlp-twice.logical.moonlet); [mixture of experts](../../crates/frontend/logical/examples/moe.logical.moonlet); [a cache](../../crates/frontend/logical/examples/decode.logical.moonlet).
