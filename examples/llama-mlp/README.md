# From a PyTorch module to two chips

The MLP of a Llama layer, `down(silu(gate x) * up x)`, small and with random weights. From top to bottom: the module, the same as a Moonlet model, its program for two chips, that program written by hand in PyTorch, and a mistake in it.

You need `moonlet` ([install](../../README.md#install)) and Python with NumPy. The Python files also need PyTorch, and `distributed.py` needs [`moonlet` for Python](../../crates/frontend/python/README.md). What they write is in this folder already, so you can also read on without them.

```console
$ cp -r examples/llama-mlp my-mlp && cd my-mlp
```

## 1. The module

[`mlp.py`](mlp.py) has nothing of Moonlet:

```python
class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

This writes its weights and an input to `inputs/`, and its result to `expected.npy`:

```bash
python mlp.py
```

## 2. The same as a model

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
```

The axes have names now. `*[hidden]` multiplies and sums over `hidden`, whichever place it has, so nothing has to be transposed. The order in `{ffn, hidden}` is that of the file: `nn.Linear` keeps its weight as {out, in}.

A person or an agent wrote these lines, so they can be wrong. Run them on one chip, with the same input:

```console
$ moonlet compile one-chip.place.moonlet -o one-chip.system.moonlet
$ moonlet split one-chip.system.moonlet -o one-chip
one-chip: p0.prog run.plan system.moonlet
$ moonlet run one-chip --inputs inputs --results out | tail -n 1
mlp : {tok:6, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> y, expected = np.load('out/mlp.npy'), np.load('expected.npy')
> print(y.shape == expected.shape and np.allclose(y, expected, atol=1e-6))"
True
```

For another module, this step is a skill: [`skills/pytorch-to-moonlet`](../../skills/pytorch-to-moonlet/SKILL.md) has the instructions, for an agent or a person, and a script that compares. [`translated.py`](translated.py) says which weight is which:

```bash
python ../skills/pytorch-to-moonlet/scripts/check.py translated.py mlp.logical.moonlet
```

It takes new random numbers three times, and exchanges `gate` and `up` to see that this is noticed.

## 3. Two chips

The placement gives each chip half of `ffn`. The compiler finds what that needs:

```console
$ cat two-chips.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
$ moonlet compile two-chips.place.moonlet -o two-chips.system.moonlet
$ cat two-chips.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:6, hidden:4} f32 ^
  chip:ld2: load gate ← ext → gate : {ffn:16/chip, hidden:4} f32
  chip:ld3: load up ← ext → up : {ffn:16/chip, hidden:4} f32
  chip:ld4: load down ← ext → down : {hidden:4, ffn:16/chip} f32
  chip:m1: matmul x[tok, hidden], gate[ffn/chip, hidden] contract=hidden → wide_dot : {tok:6, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu wide_dot[tok, ffn/chip] → wide_silu : {tok:6, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul x[tok, hidden], up[ffn/chip, hidden] contract=hidden → wide_dot_2 : {tok:6, ffn:16/chip} f32  after(chip:ld1, chip:ld3)
  chip:e2: mul wide_silu[tok, ffn/chip], wide_dot_2[tok, ffn/chip] → wide : {tok:6, ffn:16/chip} f32  after(chip:e1, chip:m2)
  chip:m3: matmul wide[tok, ffn/chip], down[hidden, ffn/chip] contract=ffn → mlp.p : {tok:6, hidden:4} f32 +chip  after(chip:e2, chip:ld4)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:6, hidden:4} f32 ^  after(chip:m3)
  return mlp
```

Everything up to the last product stays on its chip. Why is there an `all_reduce`?

```console
$ moonlet why two-chips.system.moonlet nvswitch:ar1 --place two-chips.place.moonlet
nvswitch:ar1  all_reduce mlp.p → mlp  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m3 matmul sums over ffn (sum ffn), and ffn is split over chip
             m1 matmul, e1 silu, m2 matmul, e2 mul keep ffn
             ld2 load gate, ld3 load up, ld4 load down read only the device's
               piece of ffn
  needed by  the result mlp must be the complete sum
  begins at  two-chips.place.moonlet:5: chip: ffn
```

## 4. The same by hand, in PyTorch

[`distributed.py`](distributed.py) does this with `torch.distributed`. Each rank cuts its half out of the weights:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

```python
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")
```

`log.call` calls the function, and takes the names of its arguments for the inputs of the model. What it returns is the result. Which piece of `gate` a rank has is not said, so it must be the one of the system file, and the cells are compared below. For a program that is a module, `Log(folder, model)` does the same with the names of its weights. The program also compares the numbers, and prints `as the whole module: True`:

```bash
torchrun --nproc-per-node 2 distributed.py logs/right
```

Does it do what the system file says, and with the same weights?

```console
$ moonlet follow two-chips.system.moonlet logs/right --inputs inputs
matches
```

## 5. A mistake

The same without the `all_reduce`. Shapes and types are right, nothing fails, and both ranks have a result. It prints `as the whole module: False`:

```bash
torchrun --nproc-per-node 2 distributed.py logs/no-reduce
```

```console
$ moonlet follow two-chips.system.moonlet logs/no-reduce --inputs inputs
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It names the value that the ranks have instead, and the line of the system file that they do not do.

## What was checked, and how

| Step | Checked by | Not checked |
|---|---|---|
| module → model | the values, for one input | other inputs; other settings of the module |
| model → system file | `moonlet compile`, which compares the two as expressions | |
| system file → program by hand | `moonlet follow`, from the logs | the parts of the program that did not run |

More: [getting started](../../docs/getting-started.md), and [`moonlet follow`](../../docs/comparing.md#did-a-pytorch-program-do-what-the-ir-says).
