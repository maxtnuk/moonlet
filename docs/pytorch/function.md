# Functions in another form

Your code computes a state for all tokens at once with a matrix, and the model computes it token by token. [`moonlet follow`](../commands/follow.md) cannot compare such steps. But mistakes with several devices are mostly *around* such a function: a missing sum, or a divided axis that has to be whole. So give the function a name in the model, and say with `ops=` which one it is:

```python
with Log(folder, cells=True, ops={"decayed_sum": decayed}) as log:
```

In the model, `op` says which axes the function needs whole. Those of `*` can be divided. The operands have the names of the arguments:

```console,wrap
$ head -5 examples/decayed-sum/layer/layer.logical.moonlet
op decayed_sum x{*, tok}, rate{*} -> {*, tok}

layer(x : {tok:8, hidden:4}, up : {h:6, hidden}, rate : {h}, down : {hidden, h}):
  y = decayed_sum(x *[hidden] up, rate, tok=tok)
  return y *[h] down
$ moonlet compile examples/decayed-sum/layer -o one-op.system.moonlet
examples/decayed-sum/layer: model layer, topology two-chips, placement two-chips
$ moonlet follow one-op.system.moonlet examples/decayed-sum/logs/right
matches, if the inputs have the cells that the plan says, and decayed_sum is what decayed computes
  note: the run does not say which cells of down, rate, up each rank has, and they are taken for those of the plan. --inputs compares them
  note: the inside of decayed (decayed.py:6) was not compared. It was called with x[tok, h], rate[h], and gave [tok, h]
$ moonlet follow one-op.system.moonlet examples/decayed-sum/logs/no-reduce
different
  rank 0 1, layer.py:30: the result is layer.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of layer.p
```

The run without the mistake, as [a page](page.md):

```console
$ moonlet show examples/decayed-sum/logs/right --html decayed.html
decayed.html: open it in a browser
```

<!-- page: decayed.html at step 7 -->

- **step 7**: `decayed.py:11` ends the inside of the function. In the plan, all from **step 2**, `decayed.py:8`, to here is one line.
- **step 9**: `layer.py:19` adds the parts of the two ranks. This is around the function, and is compared.

## Compare the function alone

**A mistake inside the function is not found.** So the condition stays, also with `--inputs`, and the exit code is 1. The note says with which axes and settings the function was called.

Compare it alone, on one device and with random numbers. Write what it should compute as a model, and in a Python file what to call:

```python
def example():
    return decayed, (torch.randn(8, 6), torch.rand(6))
```

```bash
python skills/pytorch-to-moonlet/scripts/check.py examples/decayed-sum/decayed.py examples/decayed-sum/decayed.logical.moonlet
```

## What `ops=` takes

- **A function or a module,** for one line `op …` of the model. Its operands are the arguments with these names, or else those in their place. Every tensor that it gets has to be one.
- **The axes of the result,** if the sizes do not say which it has. The answer is then `unclear` and shows what to write: `ops={"decayed_sum": (decayed, "[tok, h]")}`. Two axes in one dimension are `heads·hd`. For several results, it is one text for each.
- If the function returns more than the instruction has, the rest is not known.

The answer is `unclear` if the function was never called, reads a tensor that is none of its arguments, writes to one that was there before, or communicates. A module that reads weights of its own cannot stand for an instruction, since these are no arguments.

The log still has the inside. So the same log can be compared with a plan whose model writes the function out.
