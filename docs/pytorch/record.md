# Record a run

Open a `Log` around **one** call of the layer. For a function, `log.call` does the call:

```python
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")
```

The arguments are the inputs of the plan, by their names, and what comes back is the result. For an `nn.Module`, the inputs are its weights and the arguments of `forward`:

```text
from moonlet.torch import Log

names = {"gate_proj.weight": "gate", "up_proj.weight": "up", "down_proj.weight": "down"}
with torch.no_grad(), Log("logs/right", layer, names=names, cells=True):
    y = layer(x)
```

Start the program as always. Each rank writes one file, `rank0.log` and so on:

```bash
torchrun --nproc-per-node 2 distributed.py logs/right
```

Then compare the folder with the plan: `plan.follow("logs/right")`. [Check a PyTorch layer, step by step](../pytorch.md) shows how the plan is made. Without a plan, `show("logs/right", "run.html")` [draws the run](page.md).

## Compare at the end of the program

The program can also ask by itself. All ranks close their logs first, and then one of them compares:

```python
dist.barrier()  # until all ranks have closed their logs
if rank == 0:
    whole = {"x": x.numpy(), "gate": gate.numpy(), "up": up.numpy(), "down": down.numpy()}
    answer = compile(placement).follow(log, inputs=whole)
    print(answer)
    assert answer
```

`log` is the `Log` of the `with` above it, and `whole` has the [undivided weights](weights.md). [The whole program](../../examples/llama-mlp/compare_itself.py) runs like the other one:

```bash
torchrun --nproc-per-node 2 compare_itself.py
```

## What you need

The Python package, `pip install ./crates/frontend/python` in the folder of the repository, and PyTorch 2.14 to 2.16. No GPU is needed: `gloo` on a CPU does.

| You want to | Python |
|---|---|
| write logs with `moonlet.torch`, compare them with a plan that is a file, `Plan.of(Path("mlp.system.moonlet")).follow("logs")`, and draw a run with `show` | 3.12 or newer |
| write a model and divide it: `build`, `Placement`, `compile` | 3.14 or newer |

So a program that runs with Python 3.12 writes its logs there. Make the plan with Python 3.14 and `plan.save("mlp.system.moonlet")`, or take the logs there: they are the same files in all versions.

## What to look out for

- **`names`** is for weights that the plan calls something else. See [Name the inputs and weights](names.md).
- **`cells=True`** also writes the numbers of the inputs, as `rank<k>.<input>.npy`. Without them, nobody can say whether a rank has [the right piece of a weight](weights.md).
- **One log is one call.** A second one is an error.
- **A table that the model makes when it is built,** such as `inv_freq` of a rotary embedding, is older than the log, and the answer is `unclear`. Make it again while the log is open, with the same function: `layer.rotary.inv_freq = make_inv_freq()` before `y = layer(x)`. Or let the plan have it as an input, `freq: {j}`.
- **Only what runs is recorded.** Another branch, another size or another number of ranks needs another log.
- **Use a new folder for each run.** `plan.follow` reads all files in it that end in `.log`.

**A `DTensor`** is logged as the piece of this rank, with the place where it begins, and with the operations and collectives that PyTorch does with the pieces. It is no input of the log if the pieces are parts of a sum (`Partial`), or if its cells are not next to one another in the whole tensor. A warning says so.

The whole program is [`distributed.py`](../../examples/llama-mlp/distributed.py). What a log looks like inside: [Format of a PyTorch log](log.md).

Next: [Read the answer of a comparison](answers.md), or first [name the inputs and weights](names.md) if your names are not those of the plan.
