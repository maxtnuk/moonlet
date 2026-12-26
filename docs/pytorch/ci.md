# Check every change in CI

This is a test for `pytest`. It runs the program on two ranks, and compares its log with the plan:

```python
def test_two_ranks(tmp_path):
    subprocess.run(["torchrun", "--nproc-per-node", "2", "distributed.py", tmp_path], cwd=HERE, check=True)
    assert compile(placement).follow(tmp_path, inputs=HERE / "inputs")
```

```bash
pytest test_two_ranks.py
```

The whole file is [`test_two_ranks.py`](../../examples/llama-mlp/test_two_ranks.py), and [Check a PyTorch layer, step by step](../pytorch.md) explains the rest of its folder. Keep the model, the placement and [the whole inputs](weights.md) next to your code like this.

If the `all_reduce` is missing, `pytest` says where:

```text,wrap
E  assert <different: rank 0 1, distributed.py:19: mlp.p is only this rank's part of a sum, and distributed.py:34 uses it before an all_reduce adds up the parts. The run never does that one, nvswitch:ar1 in the plan (and 1 more)>
```

- **Always give `inputs=`.** Without it, the test fails also for a right run, because nobody has looked at the pieces of the weights.
- **Only `matches` passes.** `looks equal` and `unclear` fail too, although the program can be right. So a harmless change can fail the test: read [the answer](answers.md).
- **A [`broadcast`](broadcast.md) more than in the plan is only told in a note,** if every rank has the value anyway, or loads a piece of it. The test passes, so print the answer if you want to find such calls. The same holds for a rank that [reads a whole weight](weights.md#a-rank-that-reads-a-whole-weight) and cuts its piece.
- **With [`ops=`](function.md)** there is always a condition. Say in the test which one you accept:

  ```text
  assert answer.kind == "matches if"
  assert answer.conditions == ("decayed_sum is what decayed computes",)
  ```
- **The plan is made anew each time,** from the model and the placement.
- **No GPU is needed:** `gloo` on a CPU does. The inputs can be small and random.

## What the check does not see

- **A kernel that computes something wrong.** The log has the operations and not their results.
- **What did not run:** other branches, other sizes, other numbers of ranks.
- **Backward passes.** Only inference has been tried.
- **A mistake in the model.** Then a right program is `different`, or a program with the same mistake `matches`. [Compare the model with the layer](model.md) first.

More limits are in [Status and limits](../status.md#following-a-pytorch-program).
