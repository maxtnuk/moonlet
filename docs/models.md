# Writing a model

A model says what is computed, before anyone thinks about devices: functions of tensors whose axes have names. A [placement](placements.md) divides it over devices later.

A file has sizes (`dim`), groups of weights (`params`) and functions:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat mlp.logical.moonlet
dim tok:8, hidden:4, ffn:16

params Mlp:
  gate, up : {hidden, ffn}
  down     : {ffn, hidden}

mlp(x : {tok, hidden}, p : Mlp):
  gate = silu(x *[hidden] p.gate)
  return (gate * (x *[hidden] p.up)) *[ffn] p.down
```

`moonlet show` checks it and prints one computation per line:

```console
$ moonlet show mlp.logical.moonlet
mlp(x : {tok:8, hidden:4} f32,
    p_gate : {hidden:4, ffn:16} f32,
    p_up : {hidden:4, ffn:16} f32,
    p_down : {ffn:16, hidden:4} f32):
  gate_gate = x ·[hidden] p_gate
  gate = silu(gate_gate)
  up = x ·[hidden] p_up
  mul = gate ⊙ up
  mlp = mul ·[ffn] p_down
  return mlp
```

The names of the values come from the text around them, so they stay when you add a line elsewhere. `·[…]`, `⊙` and `→` are an older way to write `*[…]`, `*` and `->`, and can be read as well.

## Go on

| You want to | Read |
|---|---|
| find how an operation is written | [All operations](models/operations.md) |
| write an attention layer | [Write an attention layer](models/attention.md) |
| repeat a layer | [Repeat a layer](models/layers.md) |
| keep a state from one token to the next | [Keep a state from token to token](models/tokens.md) |
| write a convolution, or pooling | [Convolution and pooling](models/windows.md) |
| multiply by a number, or by the size of an axis | [Use numbers in a formula](models/numbers.md) |
| write `bf16`, or a mix of types | [Choose element types](models/types.md) |
| leave the number of tokens open | [Leave a size open](models/open-sizes.md) |
| have the axes of the result in a certain order | [Choose the order of the axes of a result](models/result-order.md) |
| use an operation that is not here | [Use an operation of your own](models/own-operations.md) |
| find a mistake | [Check a model](models/mistakes.md) |
| know what is not possible | [What a model cannot do](models/limits.md) |
| write the text from a program | [Write a model from a program](models/generated.md), or the package for [Python](../crates/frontend/python/README.md) |
| translate a PyTorch module | [the skill `pytorch-to-moonlet`](../skills/pytorch-to-moonlet/SKILL.md) |

More examples: [Llama 3](../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with positions, layers and an MLP; [two kinds of layers](../crates/frontend/logical/examples/mixed-layers.logical.moonlet); [the same function with another axis](../crates/frontend/logical/examples/mlp-twice.logical.moonlet); [mixture of experts](../crates/frontend/logical/examples/moe.logical.moonlet); [a cache](../crates/frontend/logical/examples/decode.logical.moonlet).
