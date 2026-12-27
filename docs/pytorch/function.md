# Compare around a function: `ops=`

Your code computes a state for all tokens at once with a matrix, and the model computes it token by token. `plan.follow` cannot compare such steps. But mistakes with several devices are mostly *around* such a function: a missing sum, or a divided axis that has to be whole. So give the function a name in the model, and say with `ops=` which one it is:

```python
with Recorder(folder, cells=True, ops={"decayed_sum": decayed}) as rec:
```

In the model, `@op` stands above the shapes of the function. It needs an axis with a name, `tok`, whole, and those of `*rest` can be divided. The operands have the names of the arguments:

```python
@op
def decayed_sum[*rest, tok](x: {*rest, tok}, rate: {*rest}) -> {*rest, tok}: ...


def layer[tok, hidden, h](x: {tok, hidden}, up: {h, hidden}, rate: {h}, down: {hidden, h}) -> {tok, hidden}:
    y = decayed_sum(dot(x, up, over=hidden), rate, tok=tok)
    return dot(y, down, over=h)
```

The placement divides `h` over two chips, and `plan.follow` compares a run with the plan. For a run without an `all_reduce` after the function, it prints:

<!-- run:
cp -r examples/decayed-sum my-sum && cd my-sum
python check_layer.py run/no-reduce
-->
```console,wrap
different
  rank 0 1, layer.py:17: `layer.p` is used at layer.py:30 before the ranks added up their parts
    note: the run never does this `all_reduce`, which is `nvswitch:ar1` in the plan
  help: add up what layer.py:17 makes with an `all_reduce` over the ranks [0, 1], before layer.py:30 uses it
```

and for the right one:

<!-- run: python check_layer.py run/right -->
```console,wrap
matches, if the inputs have the cells that the plan says, and `decayed_sum` is what `decayed` computes
  help: `inputs=` compares the cells of the inputs
  note: the run does not say which cells of `down`, `rate`, `up` each rank has, so those of the plan are assumed
  note: the inside of `decayed` (decayed.py:6) was not compared. It was called with `x[tok, h]`, `rate[h]`, and gave `[tok, h]`
```

`show` draws [a page](page.md) of the run:

<!-- page: decayed.html at step 7 -->

- **step 7**: `decayed.py:11` ends the inside of the function. In the plan, all from **step 2**, `decayed.py:8`, to here is one line.
- **step 9**: `layer.py:19` adds the parts of the two ranks. This is around the function, and is compared.

## Compare the function alone

**A mistake inside the function is not found.** So the condition stays, also with `inputs=`, and the answer is not true. The note says with which axes and settings the function was called.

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
- **A piece of another size** than those of the other ranks, such as 25 of 49 rows, can be the only tensor that a function gets, if the instruction computes each row for itself. What it gives for [zeros after the end](padding.md) is not known.

The answer is `unclear` if the function was never called, reads a tensor that is none of its arguments, writes to one that was there before, or communicates. A module that reads weights of its own cannot stand for an instruction, since these are no arguments.

The recording still has the inside. So the same recording can be compared with a plan whose model writes the function out.

Try it: `cd examples/decayed-sum && python check_layer.py run/right`, [the whole file](../../examples/decayed-sum/check_layer.py)
