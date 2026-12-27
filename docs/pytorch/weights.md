# Check the pieces of the weights

To compare the pieces, `plan.follow` needs two things: the cells in the recording, from `Recorder(…, cells=True)`, and [the whole weights](#saving-the-whole-weights), as `inputs=`.

In this run, both ranks took the *first* half of each weight. All shapes are right, and so is the communication. Without the weights, `plan.follow` cannot know:

```python
print(placement.compile().follow("run/first-half"))
```

<!-- run:
cp -r examples/llama-mlp my-layer && cd my-layer
python -c '
from plan import placement
print(placement.compile().follow("run/first-half"))'
-->
```console,wrap
matches, if the inputs have the cells that the plan says
  help: `inputs=` compares the cells of the inputs
  note: the run does not say which cells of `down`, `gate`, `up` each rank has, so those of the plan are assumed
```

The answer has a condition, so it **is not true**, and an `assert` fails. With the whole weights, `plan.follow` checks the condition and finds the mistake. `inputs="inputs"` is the folder with their files:

```python
    answer = plan.follow(run, inputs="inputs")
    print(answer)
```

For the same recording, this prints:

<!-- run: python check_run.py run/first-half -->
```console,wrap
different
  rank 1: has the piece of rank 0, and not its own, in all 3 inputs that are divided
    note: rank 1 has 0.2576315999031067 at [ffn 8, hidden 0] of `gate`, and not 0.3300299048423767
  help: let each rank take its own piece. For rank 1 that is `ffn` 8:16 of `gate`
```

and for a run in which each rank has its own half:

<!-- run: python check_run.py run/right -->
```console,wrap
matches
```

Arrays do as well as files: `inputs={"x": x, "gate": gate, "up": up, "down": down}`.

Without a plan and without the weights, [a page of the run](page.md) already has a hint, as the ranks wrote the same cells. `show("run/first-half", "first-half.html")` draws it:

<!-- run:
python -c '
from moonlet.view import show
show("run/first-half", "first-half.html")'
-->

<!-- page: first-half.html at step 6 -->

- **step 1**: `distributed.py:18` multiplies with the first weight. Both ranks have the same cells of it.
- **step 6**: `distributed.py:21` adds two copies of the same cells. The page says so at the top.

## A rank that reads a whole weight

Many programs read all of a weight on every rank, and then cut it:

```text
gate = load("gate").chunk(2, 0)[rank]
```

A device of the plan loads only its piece. If the rank only cuts the weight, the answer is `matches`, with a note:

```text,wrap
matches
  note: every device reads all of `gate`, not only its piece (256 bytes a rank, and 128 in the plan)
```

- **Name the whole weight in the recording,** before it is cut. Then `inputs=` compares all its cells on each rank.
- **A wrong piece is still a mistake,** also on one rank only.
- **A rank that computes with the whole weight,** such as with a `matmul`, does something else than the plan, if it has only a piece there. The answer is then not `matches`, even if the numbers are right.
- **A bias on the other side of an `all_gather` is right.** `all_gather(x @ w) + bias` needs all of `bias`, and a plan that adds it first loads a piece. The answer is `matches`, with a note: ``rank 0 1 have all 8 cells of `bias`, and 4 in the plan``. It is also right if the plan adds the bias after the `all_gather` and the program before it. A factor in place of the bias is treated in the same way.
- **Memory is not checked,** only told in the note.

## Saving the whole weights

The folder for `inputs=` needs one file for each input of the model: `inputs/gate.npy` for `gate`. Write them from the undivided weights, **and not with the code that cuts them**, or both have the same mistake. A module that exists only cut for a rank can be made as rank 0 of 1, which cuts nothing. [`mlp.py`](../../examples/llama-mlp/mlp.py) does it like this:

```python
        for name, weight in mlp.named_parameters():
            np.save(f"inputs/{name.removesuffix('_proj.weight')}.npy", weight)
```

- **The file has the axes of the plan.** For a weight with `q[head·hd, hidden]` in [`names`](names.md), save `weight.unflatten(0, (heads, -1))`.
- **The cells must be equal,** also in the last digit.
- **The recording needs the cells too:** `Recorder(folder, cells=True)`. An input whose cells were not written makes the answer `unclear`.
- For a tensor of PyTorch as an array, write `weight.detach().numpy()`.
- The weights can be small and random. This is about the program that cuts them, and not about what is in them.

Next: [Check every change in CI](ci.md).
