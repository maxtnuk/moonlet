# Repeat a layer

A function can call others, and a loop over a `Stack` calls one for each layer:

```python
class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[hidden, ffn, layer](Params):
    first: Mlp[hidden, ffn]
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return x + dot(silu(dot(x, p.up, over=hidden)), p.down, over=ffn)


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer]) -> {tok, hidden}:
    x = mlp(x, p.first)
    for q in p.layers:
        x = mlp(x, q)
    return x


model = build(net, {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3})
```

`Stack[layer, Mlp[…]]` is one `Mlp` for each `layer`. The body of the loop has to be one call, with what goes from layer to layer first. A name can be used again: `x = …` makes a new value, and the old one is out of reach. [Repeat a layer in Python](../python/layers.md) has settings, and layers that are ready.

## The text of it

The loop stays a loop:

```console
$ python crates/frontend/python/examples/layers.py
dim tok:8, hidden:4, ffn:16, layer:3

params Mlp:
  up   : {hidden, ffn}
  down : {ffn, hidden}

params Net:
  first  : Mlp
  layers : Mlp over layer

mlp(x, p) -> {tok, hidden}:
  return x + silu(x *[hidden] p.up) *[ffn] p.down

net(x : {tok, hidden}, p : Net) -> {tok, hidden}:
  x = mlp(x, p.first)
  x = repeat mlp over layer (x, p.layers)
  return x
```

`Mlp over layer` is the `Stack`. `repeat` calls `mlp` once per layer: the first argument is what goes from layer to layer, and the others give each layer its part. More forms:

| Text | Python |
|---|---|
| `repeat f over layer[0..2] (x, p.layers)`: only layers 0, 1 and 2. **The last number is included** | `for q in p.layers[:3]: x = f(x, q)` |
| `x, y = repeat f over layer (x, y ; p.layers)`: two values go from layer to layer | `for q in p.layers: x, y = f(x, y, q)` |

These are only in the text:

- `x, all = repeat f over layer (x ; p)`: `f` returns one value more than goes to the next layer. `all` has these of all layers, with the axis `layer` in front. `all[layer=2]` is that of one layer.
- `mlp(x, p, ffn=wide)`: in this call, the axis `ffn` of `mlp` is `wide`. For its weights write `Mlp(ffn=wide)`. Python finds this out from the shapes.

The axis can also be [that of the tokens](tokens.md).

## Files

`moonlet run --inputs` reads the weights of the layers from these files. Without `.npy`, these are also their names in a plan:

| In the model | Files |
|---|---|
| `f(x : {h}, w : {layer:4, h})` | `w.npy`, with all layers |
| `f(x : {h}, p : W over layer)`, and `W` has `w : {h}` | `p_w@0.npy` to `p_w@3.npy`, one for each layer |

A device reads only its own layers from `w.npy`. The file always has all of them, also if the model repeats only `layer[0..2]`. The second row then needs only `p_w@0.npy` to `p_w@2.npy`. With layers in layers, the outer layer is the number after `@`: `p_w_l1@0.npy` is layer 1 inside of layer 0.

## In a plan

If the layers are all of an axis and one value goes through, they stay a function in the text of a plan. Otherwise they are written out one by one, and each line ends with its layer: `# layer=3`. A `repeat` in a function that is itself repeated is always written out. With `Options::loops`, which `moonlet compile --loops` sets, more layers stay a function: those that give several values, or read entries of an input or of a value that is computed. The plan then has a line like `last, all = repeat step over tok (S ; k_mul, v)`.
