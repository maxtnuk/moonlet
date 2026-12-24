# Repeat a layer

A function can call others. Its inputs need no types if something in the file calls it. A name can be used again: `x = x + y` makes a new value, and the old one is out of reach.

```text
params Net:
  first  : Mlp
  layers : Mlp over layer

net(x : {tok, hidden}, p : Net):
  x = x + mlp(x, p.first)
  return repeat mlp over layer (x, p.layers)
```

`Mlp over layer` is one `Mlp` for each `layer`. `repeat` calls `mlp` once per layer: the first argument is what goes from layer to layer, and the others give each layer its part. More forms:

- `repeat f over layer[0..2] (x, p)`: only layers 0, 1 and 2. **The last number is included.**
- `x, y = repeat f over layer (x, y ; p)`: two values go from layer to layer.
- `x, all = repeat f over layer (x ; p)`: `f` returns one value more than goes to the next layer. `all` has these of all layers, with the axis `layer` in front. `all[layer=2]` is that of one layer.
- `mlp(x, p, ffn=wide)`: in this call, the axis `ffn` of `mlp` is `wide`. For its weights write `Mlp(ffn=wide)`.

The axis can also be [that of the tokens](tokens.md).

## Files

`moonlet run --inputs` reads the weights of the layers from these files:

| In the model | Files |
|---|---|
| `f(x : {h}, w : {layer:4, h})` | `w.npy`, with all layers |
| `f(x : {h}, p : W over layer)`, and `W` has `w : {h}` | `p_w@0.npy` to `p_w@3.npy`, one for each layer |

A device reads only its own layers from `w.npy`. The file always has all of them, also if the model repeats only `layer[0..2]`. The second row then needs only `p_w@0.npy` to `p_w@2.npy`. With layers in layers, the outer layer is the number after `@`: `p_w_l1@0.npy` is layer 1 inside of layer 0.

## In the output

If the layers are all of an axis and one value goes through, they stay a function in the output. Otherwise they are written out one by one, and each line ends with its layer: `# layer=3`. A `repeat` in a function that is itself repeated is always written out. With `Options::loops`, which `moonlet compile --loops` sets, more layers stay a function: those that give several values, or read entries of an input or of a value that is computed. The output then has a line like `last, all = repeat step over tok (S ; k_mul, v)`.
