# A function in another form than the model

The function in [`decayed.py`](decayed.py) computes a sum in which older tokens count less, for all tokens at once with a matrix. A model computes it token by token. `Plan.follow` cannot say that these are the same, so the function stands for one instruction, and is compared alone. [Compare around a function: `ops=`](../../docs/pytorch/function.md) says how.

| File | What it is |
|---|---|
| [`decayed.py`](decayed.py), [`decayed.logical.moonlet`](decayed.logical.moonlet) | the function, and the same as a model |
| [`layer`](layer) | the folder of a layer with the function as one instruction, and its placement on two chips |
| [`layer.py`](layer.py) | the program for two chips |
| [`check_layer.py`](check_layer.py) | the same model and placement as in `layer`, in Python, to compare a run with |
| `run/right`, `run/no-reduce` | the recording of `layer.py`, and the one without the `all_reduce` |

To record them again, in this folder:

```bash
torchrun --nproc-per-node 2 layer.py run/right        # as on one rank: True
torchrun --nproc-per-node 2 layer.py run/no-reduce    # as on one rank: False
```
