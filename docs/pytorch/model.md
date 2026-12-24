# Write a model of your layer

`moonlet follow` measures your code by a model of it. So first see that the model computes what the layer does on one device:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ cat one-chip.topo.moonlet one-chip.place.moonlet
level chip device
level node = chip × 1  nvswitch bw=900
place mlp on G:
$ moonlet compile . --topo one-chip --place one-chip -o one-chip.system.moonlet
.: model mlp, topology one-chip, placement one-chip
$ moonlet run one-chip.system.moonlet --inputs inputs --results out
1 devices, one process each: 2104806
mlp : {tok:6, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> print(np.allclose(np.load('out/mlp.npy'), np.load('expected.npy'), atol=1e-6))"
True
```

`inputs/` has the weights and an input of the undivided layer, one `.npy` file for each input of the model, and `expected.npy` has its result. [`mlp.py`](../../examples/llama-mlp/mlp.py) wrote both.

If your module exists only cut for a rank, make it as rank 0 of 1, in a group of one process. Then it cuts nothing: save its `named_parameters()`, an input and the result.

## How PyTorch looks as a model

This is the feed-forward layer of a Llama model, first as a part of the module:

```text
wide = F.silu(self.gate_proj(x)) * self.up_proj(x)
return self.down_proj(wide)
```

and as a model, `mlp.logical.moonlet`:

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
```

- **Weights are inputs,** like `x`. `nn.Linear` keeps its weight as {out, in}, so `gate` is `{ffn, hidden}`.
- **`x *[hidden] gate`** multiplies and sums over `hidden`: a matrix product. `*` alone works on each cell.
- **An axis needs its size only once.** The sizes are those of the whole layer, not of the piece on one rank.
- **Copy the numbers of your code,** such as the `eps` of a norm: `rmsnorm(x, over=hidden, eps=1e-6) * w`, where `w` is its weight. Without `eps`, it is 1e-5.
- **Write it as your code computes it.** For `x @ (a + b)`, write `x *[hidden] (a + b)`, and not two products. Then `moonlet follow` says `matches`, and otherwise at best `looks equal`.

[All operations](../models/operations.md) are on one page. What is not there is written as a formula: `F.gelu` with `approximate="tanh"`, `F.layer_norm` and others [are here to copy](../../skills/pytorch-to-moonlet/operations.md#functions-of-each-cell). For a longer module there is [a skill](../../skills/pytorch-to-moonlet/SKILL.md), for an agent or for you: PyTorch and the same as a model in pairs, and a script that compares both on random numbers.

**A mistake in the model** makes a right program `different`. If the program has the same mistake, it `matches`. That is why the comparison above comes first.

Next: divide it. For one axis, the topology and the placement are as in [the example](../pytorch.md#what-you-write); for attention, see [Divide attention as PyTorch does](attention.md). Then [record a run](record.md).
