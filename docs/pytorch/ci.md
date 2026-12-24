# Check every change in CI

Keep the model, the topology, the placement and [the whole inputs](weights.md) next to the code. Then run this on every change:

```bash
set -e
rm -rf plan.system.moonlet logs/ci
moonlet compile two-chips.place.moonlet -o plan.system.moonlet
torchrun --nproc-per-node 2 distributed.py logs/ci
moonlet follow plan.system.moonlet logs/ci --inputs inputs
```

The files are those of [`examples/llama-mlp`](../../examples/llama-mlp/README.md), and [Check a PyTorch layer, step by step](../pytorch.md) explains them.

- **Always give `--inputs`.** Without it, the check fails also for a right run, because nobody has looked at the pieces of the weights.
- **Only `matches` passes.** `looks equal` and `unclear` fail too, although the program can be right. So a harmless change can fail the check: read [the answer](answers.md), and not only the exit code.
- **A [`broadcast`](broadcast.md) more than in the plan is only told in a note,** if every rank has the value anyway, or loads a piece of it. The check passes, so read the notes if you want to find such calls. The same holds for a rank that [reads a whole weight](weights.md#a-rank-that-reads-a-whole-weight) and cuts its piece.
- **With [`ops=`](function.md)** the exit code stays 1. Look at the first line instead: `moonlet follow … --inputs inputs | head -1` has to be exactly `matches, if decayed_sum is what decayed computes`.
- **Remove the old plan first,** as above: `moonlet compile -o` does not write over a file.
- **No GPU is needed:** `gloo` on a CPU does. The inputs can be small and random.

## What the check does not see

- **A kernel that computes something wrong.** The log has the operations and not their results.
- **What did not run:** other branches, other sizes, other numbers of ranks.
- **Backward passes.** Only inference has been tried, and not with NCCL.
- **A mistake in the model.** Then a right program is `different`, or a program with the same mistake `matches`. [Compare the model with the layer](model.md) first.

More limits are in [Status and limits](../status.md#following-a-pytorch-program).
