# Name the inputs and weights

[`moonlet follow`](../commands/follow.md) has to know which tensor of your program is which input of the plan. If a weight is called `gate_proj.weight` in PyTorch and `gate` in the plan, the `Log` gets both names:

```text
from moonlet.torch import Log

names = {"gate_proj.weight": "gate", "q_proj.weight": "q[head·hd, hidden]"}
with torch.no_grad(), Log("logs/right", layer, names=names, cells=True):
    y = layer(x)
```

The names of the plan stand after `load`:

```console
$ moonlet compile examples/llama-mlp --topo two-chips --place two-chips -o - | grep " load "
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
  chip:ld1: load x ← ext → x : {tok:6, hidden:4} f32 ^
  chip:ld2: load gate ← ext → gate : {ffn:16/chip, hidden:4} f32
  chip:ld3: load up ← ext → up : {ffn:16/chip, hidden:4} f32
  chip:ld4: load down ← ext → down : {hidden:4, ffn:16/chip} f32
```

`Log(folder, model)` takes the weights, the buffers and the arguments of `forward` for the inputs, and what is returned for the results. `log.call(f, …)` does the same for a function. In a list or a dictionary the names are `xs.0` and `batch.ids`, and arguments without a name are `args.0`.

- **Only what the run reads** is in the log.
- **`names={own: plan}`.** `{layer}` is any number: `"layers.{layer}.up.weight": "layers_up"` is `layers_up@0` for layer 0. A name that only one side has makes the answer `unclear`, and both sides are listed.
- **Axes** are found by their sizes, so a weight can be {out, in} or {in, out}. If two axes have the same size, the answer is `unclear` until you name them: `"up[ffn, hidden]"`. If two axes are one dimension of the tensor, `·` or `*` stands between them, the one that counts most first: `"q[head·hd, hidden]"`.
- **A weight with several names** (tied) has the one that is in `names`, or else the first. If the plan loads it as two inputs, the answer is `unclear`.
- **Results** are the returned tensors, in their order. If the plan returns fewer, compute what it returns in a function, and use `log.call`.
- **One log is one call.** A second one is an error.
- **Single tensors.** `log.input("W", w, start=[2, 0])` says that `w` is the piece of the input `W` that begins at that cell. `start`, `whole=[…]` for the shape of all of `W`, and `axes=[…]` can be left out. Say it before the call, and an argument of the model with the same name is not written again. `log.result(y)` says that `y` is the result. [`matmul.py`](../../examples/followed/matmul.py) is written like this.

Whether each rank has the right cells of an input is another question: [Check the pieces of the weights](weights.md).

Next: [Read the answer of moonlet follow](answers.md).
