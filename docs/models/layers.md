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

`Params` and `Stack` are from `moonlet.weights`. `Stack[layer, Mlp[…]]` is one `Mlp` for each `layer`. The body of the loop has to be one call, with what goes from layer to layer first. `p.layers[:4]` are the first four layers.

## Helper functions

Functions call each other as usual, also from other files. These three take different axes:

```python
# for each number, whatever the axes are
def damped(x: {...}) -> {...}:
    return x * exp(-x)


# along the axis that is called hd in the value too
def unit[hd](x: {hd, ...}) -> {hd, ...}:
    return x / sqrt(sum(x * x, over=hd))


# along the axis that is left besides tok, whatever its name is
def share[tok, a](x: {tok, a}) -> {tok, a}:
    return x / sum(x, over=a)
```

- **Every value has a shape in the head,** also if the function names no axis: `{...}`. Without one it is taken for a [setting](#settings).
- **Weights need all their axes here too,** also those that the function does not use: `p: Mlp[hidden, ffn]`, not `p: Mlp`. So it is easier if each function gets a group of its own, as `mlp(x, p.first)` above.
- **With `...`, an axis is found by its name.** `unit` refuses `{tok, wide}`, and `share` takes it, because only one axis is left. A weight that has the axis decides too: `w: {hd}`.
- **A function returns no new axes,** only those of its inputs. So make them before the call:

```python
def layer[tok, wide, head, hd](x: {tok, wide}, y: {tok, head}) -> {tok, head, hd}:
    # head and hd are new, so they are made here: a function cannot return new axes
    h = unflatten(share(damped(x)), wide, to=(head, hd), sizes=(2, ...))
    return unit(h) * share(y)
```

```console
$ python crates/frontend/python/examples/helper_functions.py
(4, 2, 4) True
```

## Settings

Every input without a shape or weights is a setting, such as `cfg: Config`. An `if`, a `for` and arithmetic with settings are done by `build`, so only their result is in the text. This also writes out layers one by one: `for i in range(len(p.layers)): x = block(x, p.layers[i])`.

A weight of the type `… | None` is only in the model if the model reads it. In [`examples/mixed.py`](../../crates/frontend/python/examples/mixed.py), one setting decides whether there are layers with experts.

## Layers that are ready

`moonlet.layers` has `norm`, `rope`, `attention`, `mlp` and `block`, and the weights `Attention`, `Mlp` and `Block`. `norm` and `block` have a setting `eps`, which is 1e-5 if you do not give it. `attention` and `block` need two more: `causal`, whether a token sees only those before it, and `scale`, the factor of the scores, which is `hd**-0.5` in most models. [`examples/llama.py`](../../crates/frontend/python/examples/llama.py) is all of Llama 3 in two dozen lines.

## The text of it

The loop stays:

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

`w.npy` always has all layers, also if the model repeats only some. With layers in layers, the outer layer is the number after `@`: `p_w_l1@0.npy` is layer 1 inside of layer 0.

## In a plan

If the layers are all of an axis and one value goes through, they stay a function in the text of a plan. Otherwise, and in a function that is itself repeated, they are written out one by one, and each line ends with its layer: `# layer=3`. With `Options::loops`, which `moonlet compile --loops` sets, more layers stay a function: those that give several values, or read entries of an input or of a value that is computed. The plan then has a line like `last, all = repeat step over tok (S ; k_mul, v)`.
