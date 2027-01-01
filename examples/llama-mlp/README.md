# From a PyTorch module to two chips

The MLP of a Llama layer, `down(silu(gate x) * up x)`, small and with random weights. The documentation goes through this example [step by step](../../docs/pytorch.md): the model, the two chips, the recording of a run, and two mistakes. This page says what the files are and how to make them again.

| File | What it is |
|---|---|
| [`mlp.py`](mlp.py) | the module, with nothing of Moonlet. Writes `inputs/` and `expected.npy` |
| [`mlp.logical.moonlet`](mlp.logical.moonlet) | the same model as text, for the commands below |
| [`plan.py`](plan.py) | the model, the two chips and the placement in Python. Writes the plan, and a page of it |
| [`check_run.py`](check_run.py) | compares a run with the plan, and draws the run |
| [`compare_itself.py`](compare_itself.py) | runs on two chips and compares itself with the plan |
| [`test_two_ranks.py`](test_two_ranks.py) | a test of `distributed.py` for every change |
| [`dry.py`](dry.py) | compares the program for 2, 4 and 8 ranks with the plan, [without the devices](../../docs/pytorch/dry-run.md) |
| [`translated.py`](translated.py) | which weight of the module is which input of the model |
| `one-chip.*`, `two-chips.*` | topologies, and placements of the model on them. `moonlet compile . --topo two-chips --place two-chips` takes the two |
| [`distributed.py`](distributed.py) | the program for two chips by hand, with `torch.distributed` |
| `inputs/`, `expected.npy` | the weights and an input, and the result of the module |
| `run/right` | the recording of `distributed.py` |
| `run/no-reduce` | the same without the `all_reduce` |
| `run/first-half` | the same, but both ranks take the first half of the weights |
| [`attention.py`](attention.py), [`attention_plan.py`](attention_plan.py) | [attention and an MLP](../../docs/pytorch/attention.md) on two ranks, and the plan for them. `attention_inputs/` and `run/attention` are written by the first |

## Make them again

What the programs write is in this folder already, so nothing here is needed to read on. You need `moonlet` ([install](../../docs/install.md)), [`moonlet` for Python](../../crates/frontend/python/README.md) and PyTorch. Start in the folder of the repository:

```bash
cp -r examples/llama-mlp my-mlp && cd my-mlp
python mlp.py
python ../skills/pytorch-to-moonlet/scripts/check.py translated.py mlp.logical.moonlet
rm -r run
torchrun --nproc-per-node 2 distributed.py run/right        # as the whole module: True
torchrun --nproc-per-node 2 distributed.py run/no-reduce    # as the whole module: False
torchrun --nproc-per-node 2 distributed.py run/first-half   # as the whole module: False
torchrun --nproc-per-node 2 attention.py run/attention      # as the whole module: True
```

`check.py` compares the module with the model on new random numbers, three times. It also exchanges `gate` and `up`, to see that this would be noticed.

## Why there is an `all_reduce`

Everything up to the last product stays on its chip:

```console
$ moonlet compile examples/llama-mlp --topo two-chips --place two-chips -o two-chips.system.moonlet
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
$ moonlet show two-chips.system.moonlet nvswitch:ar1 --from examples/llama-mlp --topo two-chips --place two-chips
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
nvswitch:ar1  all_reduce mlp.p → mlp  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m3 matmul sums over ffn (sum ffn), and ffn is split over chip
             m1 matmul, e1 silu, m2 matmul, e2 mul keep ffn
             ld2 load gate, ld3 load up, ld4 load down read only the device's
               piece of ffn
  needed by  the result mlp must be the complete sum
  begins at  examples/llama-mlp/two-chips.place.moonlet:2: chip: ffn
```

## What was checked, and how

| Step | Checked by | Not checked |
|---|---|---|
| module → model | the values: `check.py`, for three sets of random numbers | other settings of the module |
| model → plan | `moonlet compile`, which compares the two as expressions | |
| plan → program by hand | `Plan.follow`, from a recording | the parts of the program that did not run |
