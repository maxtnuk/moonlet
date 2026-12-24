# A function in another form than the model

The function in [`decayed.py`](decayed.py) computes a sum in which older tokens count less, for all tokens at once with a matrix. A model computes it token by token. `moonlet follow` cannot say that these are the same, so the function stands for one instruction, and is compared alone. [A function in another form](../../docs/pytorch/function.md) says how.

| File | What it is |
|---|---|
| [`decayed.py`](decayed.py), [`decayed.logical.moonlet`](decayed.logical.moonlet) | the function, and the same as a model |
| [`layer.logical.moonlet`](layer.logical.moonlet), `two-chips.*` | a layer with the function as one instruction, and its placement on two chips |
| [`layer.py`](layer.py) | the program for two chips |
| `logs/right`, `logs/no-reduce` | the logs of `layer.py`, and those without the `all_reduce` |

To make the logs again, in this folder:

```bash
torchrun --nproc-per-node 2 layer.py logs/right        # as on one rank: True
torchrun --nproc-per-node 2 layer.py logs/no-reduce    # as on one rank: False
```
