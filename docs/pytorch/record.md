# Record a run

Open a `Recorder` around **one** call of the layer. For a function, `rec.call` does the call:

```python
with torch.no_grad(), Recorder(folder, cells=True) as rec:
    y = rec.call(mlp, x, gate, up, down, reduce=folder != "run/no-reduce")
```

Pass arguments as usual, by position or keyword. They are the plan's inputs, named as `mlp` defines them. For an `nn.Module`, the inputs are its weights and the arguments of `forward`:

```text
from moonlet.torch import Recorder

names = {"gate_proj.weight": "gate", "up_proj.weight": "up", "down_proj.weight": "down"}
with torch.no_grad(), Recorder("run/right", layer, names=names, cells=True):
    y = layer(x)
```

Start the program as always. Each rank writes a file, `rank0.rec` and so on, and their folder is the *recording*:

```bash
torchrun --nproc-per-node 2 distributed.py run/right
```

This starts in [`examples/llama-mlp`](../../examples/llama-mlp). Then compare the recording with the plan: `plan.follow("run/right", inputs="inputs")`. `inputs` has the [undivided weights](weights.md#saving-the-whole-weights) and `x`: without them, a right run is only `matches if`. [Check a PyTorch layer, step by step](../pytorch.md) shows how the plan is made. Without a plan, `show("run/right", "run.html")` [draws the run](page.md).

## Compare at the end of the program

The program can also ask by itself. All ranks close their `Recorder` first, and then one of them compares:

```python
dist.barrier()  # until all ranks have closed their Recorder
if rank == 0:
    whole = {"x": x.numpy(), "gate": gate.numpy(), "up": up.numpy(), "down": down.numpy()}
    answer = placement.compile().follow(rec, inputs=whole)
    print(answer)
    assert answer
```

`rec` is the `Recorder` of the `with` above it, and `whole` has the [undivided weights](weights.md). [The whole program](../../examples/llama-mlp/compare_itself.py) runs like the other one:

```bash
torchrun --nproc-per-node 2 compare_itself.py
```

## What you need

The Python package and PyTorch 2.14 to 2.16: `uv sync --group torch` [installs](../install.md) both, for a CPU. No GPU is needed, and [often no run](dry-run.md).

| You want to | Python |
|---|---|
| record with `moonlet.torch`, compare the recording with a plan that is a file, `Plan.of(Path("mlp.system.moonlet")).follow("run")`, and draw a run with `show` | 3.12 or newer |
| write a model and divide it: `Model` and `Placement` | 3.14 or newer |

A program that runs with Python 3.12 is recorded there. Make the plan with Python 3.14 and `plan.save("mlp.system.moonlet")`, or take the recording there: the files are the same.

## What to look out for

- **`names`** is for weights that the plan calls something else. See [Name the inputs and weights](names.md).
- **`cells=True`** also writes the numbers of the inputs, as `rank<k>.<input>.npy`. Without them, nobody can say whether a rank has [the right piece of a weight](weights.md).
- **One recording is one call.** A second one is an error.
- **A table that the model makes when it is built,** such as `inv_freq` of a rotary embedding, is older than the recording, and the answer is `unclear`. Make it again while the `Recorder` is open, with the same function: `layer.rotary.inv_freq = make_inv_freq()` before `y = layer(x)`. Or let the plan have it as an input, `freq: {j}`.
- **Only what runs is recorded.** Another branch, another size or another number of ranks needs another recording.
- **Use a new folder for each run.** `plan.follow` reads all files in it that end in `.rec`.

**A `DTensor`** is recorded as the piece of this rank, with the place where it begins, and with the operations and collectives that PyTorch does with the pieces. It is no input of the recording if the pieces are parts of a sum (`Partial`), or if its cells are not next to one another in the whole tensor. A warning says so.

## What it costs

The layer here is attention and an MLP with random numbers in `f32`, divided over two GPUs with NCCL. Each time is the middle one of several runs.

| tokens × hidden size | layers | without `Recorder` | with `Recorder` | with `cells=True` | files with `cells=True` |
|---|---|---|---|---|---|
| 128 × 512 | 1 | 0.5 ms | 4.6 ms | 14 ms | 9 MB |
| 512 × 1,024 | 1 | 0.6 ms | 4.1 ms | 41 ms | 36 MB |
| 512 × 1,024 | 8 | 4.1 ms | 25 ms | 0.36 s | 271 MB |
| 512 × 1,024 | 32 | 16 ms | 86 ms | 0.85 s | 1.1 GB |
| 2,048 × 2,048 | 1 | 4.2 ms | 5.3 ms | 0.25 s | 151 MB |
| 2,048 × 4,096 | 1 | 11 ms | 12 ms | 1.3 s | 570 MB |
| 2,048 × 4,096 | 4 | 44 ms | 45 ms | 4.8 s | 2.2 GB |

- **A recording is small and soon written.** It adds 2 to 4 ms for each small layer, and 2 kB on each rank. If a layer is large, the GPU is still busy while Python writes, and less than 1 ms is added.
- **`cells=True` takes longer,** because it also writes the numbers of all inputs and weights. The files were in memory. On a disk it takes as long as the disk needs for them.
- **You pay once.** A recording is one call, and a program that runs without `Recorder` is not touched.

## Next

The whole program is [`distributed.py`](../../examples/llama-mlp/distributed.py). What a recording looks like inside: [Format of a recording](recording.md).

Go on with [Read the answer of a comparison](answers.md), or first [name the inputs and weights](names.md) if your names are not those of the plan.
