# Write a model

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

## Next

[Describe the devices](topologies.md), and then [divide the model](placements.md) over them.

[All operations](models/operations.md) has how each one is written. Attention, layers that repeat, and element types are under [Larger models](advanced/models.md). You can also write a model [in Python](python.md).
