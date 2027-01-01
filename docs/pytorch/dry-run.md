# Check without the devices

`dry_run` runs your program as each rank, on one computer. The tensors have shapes but no numbers, and nothing is sent. So you can check 8 ranks before you have 8 devices:

```python
def main():
    dist.init_process_group("gloo")
    rank, ranks = dist.get_rank(), dist.get_world_size()
    own = slice(rank * FFN // ranks, (rank + 1) * FFN // ranks)
    module, x = example()
    gate, up, down = (p.weight.detach() for p in (module.gate_proj, module.up_proj, module.down_proj))
    with Recorder(f"run/dry-{ranks}", names=names) as rec:
        rec.call(mlp, x, gate[own], up[own], down[:, own])


for ranks in (2, 4, 8):
    dry_run(main, ranks)
    chips = Topology("chip").group("node", ranks, "nvswitch")
    plan = Placement(model, chips, {"chip": "ffn"}).compile()
    answer = plan.follow(f"run/dry-{ranks}")
    print(f"{ranks} ranks: {answer.kind}")
    if answer.kind != "matches if":
        sys.exit(str(answer))
```

`main` is what each rank would run with `torchrun`. Start this file with `python`, in [`examples/llama-mlp`](../../examples/llama-mlp):

```bash
python dry.py
```

```text
2 ranks: matches if
4 ranks: matches if
8 ranks: matches if
```

With the `all_reduce` left out, the answer names the line, as after a real run:

```bash
python dry.py no-reduce
```

```text,wrap
2 ranks: different
different
  rank 0 1, dry.py:21: `mlp.p` is used at dry.py:38 before the ranks added up their parts
    note: the run never does this `all_reduce`, which is `nvswitch:ar1` in the plan
  help: add up what dry.py:21 makes with an `all_reduce` over the ranks [0, 1], before dry.py:38 uses it
```

## Always `matches if`

A dry run has no numbers, so it cannot say whether a rank has [the right piece of a weight](weights.md). The condition says so: `matches, if the inputs have the cells that the plan says`. Do not give `inputs=` here. For a plain `matches`, [record a real run](record.md) with `cells=True`.

You can say where each piece begins. Then a wrong beginning is found too. Each input is told this way, in place of `rec.call`:

```text
gate = gate[own]
rec.input("gate", gate, start=[own.start, 0], axes=["ffn", "hidden"])
…
rec.result(mlp(x, gate, up, down))
```

If all ranks take the first half, the answer is:

```text
different
  rank 1: its piece of `gate` begins at [0, 0], and at [8, 0] in the plan
```

## Two axes of the same size

With 4 ranks, a piece of `gate` is 4 × 4, and the recording does not say which axis is `ffn`. Without `names`, the answer is `unclear`, and its `help:` has the line to add:

```python
names = {"gate": "gate[ffn, hidden]", "up": "up[ffn, hidden]", "down": "down[hidden, ffn]"}
```

## Code that needs the numbers

Nothing is computed, so `if gate.sum() > 0:` has no answer. The dry run stops there, and says which line it is:

```text,wrap
RuntimeError: rank 1: dry.py:20 reads a number from a tensor, and a dry run has tensors without cells
  help: take it from a shape or an argument, or else record this program on devices
```

It also stops at a shape that depends on numbers, as in `x[x > 0]`, at `.numpy()`, and at `all_gather_object`.

## What to look out for

- **Put the tensors on `cpu`.** `.cuda()` and `torch.cuda.set_device` stop with an error.
- **`main` runs in a copy of this process for each rank.** What it sets is gone afterwards: take the result from the recording. It does not work on Windows.
- **The last rank runs first, and rank 0 last.** So rank 0 may compare at the end of `main`, after a `dist.barrier()`.
- **Every shape is checked, and no number.** A token that is not in the table of an embedding is not noticed.

[More limits](../limits/pytorch.md#a-dry-run). For a test on every change, put the loop into [a test of `pytest`](ci.md).
