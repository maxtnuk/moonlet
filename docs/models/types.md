# Choose element types

The element type says how the cells of a value are stored. It stands after the shape:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat types.logical.moonlet
dim tok:8, vocab:100, hidden:16

params Net:
  embed : {vocab, hidden}
  scale : {hidden} f32

net(ids : {tok} i32, p : Net bf16):
  x = p.embed[vocab=ids]
  y = rmsnorm(convert(x, to=f32), over=hidden) * p.scale
  return convert(y, to=bf16)
$ moonlet show types.logical.moonlet
net(ids : {tok:8} i32, p_embed : {vocab:100, hidden:16} bf16, p_scale : {hidden:16} f32):
  x = p_embed[vocab = ids]
  y_f32 = convert(x, to=f32)
  y_rmsnorm = rmsnorm(y_f32, over=hidden, eps=1e-5)
  y = y_rmsnorm ⊙ p_scale
  net = convert(y, to=bf16)
  return net
```

- There are `f64`, `f32`, `f16`, `bf16`, `i64` and `i32`. A program in Rust can add others. If cells along an axis share a scale, the type names that axis: `nvfp4(hidden)`.
- `Net bf16` is for all weights in the group that do not say their own. With layers, write `Mlp bf16 over layer`.
- An input or weight that says nothing is `f32`.
- A function that is called takes what it is given, whatever its type is. If it says an element type, it must be given that one.
- **Nothing is converted by itself.** `a * b` needs the same type on both sides, and the result has it too. Only a type whose values cannot be added, such as `nvfp4`, can meet another one: the result has the other one.
- The numbers in `table[vocab=ids]` have to be whole numbers, such as `i32`.
