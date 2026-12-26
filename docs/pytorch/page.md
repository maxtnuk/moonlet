# Draw what your PyTorch code did

`show` draws the logs of a run. It needs no model, no placement and no plan, only the folder that [`Log`](record.md) wrote:

```console
$ python -c '
> from moonlet.view import show
> show("examples/followed/twice", "run.html")'
```

<!-- page: run.html at step 3 -->

At **step 2**, `matmul.py:25` adds the parts of the two ranks. At **step 3**, `matmul.py:27` adds the sum once more.

The page works like [that of a plan](../plan/page.md): when each rank does what, which piece of every value it has, and the shapes of every product. Two parts are new and stand at the top.

## What stands out

This program adds up its result twice. The page says so, with the line of the Python file:

```text,wrap
! matmul.py:27: all_reduce adds 2 copies of the same cells, so its result is 2 times what one rank gave (ranks 0 1)
if the pieces of W and x begin where the log says
```

The second line is what this depends on. A click leads to the step, which has a frame and a `!` in the times. The page opens there. Other things that stand out:

- a collective that gathers the same cells from every rank, or the pieces in the wrong order
- a collective to which some rank never comes, or where calls meet that do not fit
- a result that is read before `wait()`
- results that are parts of one sum, which nothing adds up
- two ranks that say they have the same cells of an input, and wrote others with `cells=True`

**An empty list does not mean that the run is right.** A wrong scale or a missing `silu` looks like any other program. Only [`plan.follow`](answers.md) compares a run with what you wanted.

## Say where the pieces are

Without a plan, only the program can say which cells of a weight a rank has:

```text
log.input("gate", gate, start=[8 * rank, 0], whole=[16, 4], axes=["ffn", "hidden"])
```

| You write | The page shows |
|---|---|
| nothing | the shape on one rank, with a dashed frame and `?`, and so for all that is computed from it |
| `start=` | the piece in the whole. How large that is, is taken from the pieces of all ranks |
| `whole=` | the same, and a piece that no rank has is seen to be missing |
| `axes=` | the names of the axes, instead of `gate.0` and `gate.1` |

A `DTensor` says all but the names by itself. The other part at the top lists what the logs do not say.

## Open and close modules

With `Log(folder, model)`, the logs name the modules of the model. A page with more than 40 bars then opens with one bar for what a layer computes between two collectives:

| You do | The page |
|---|---|
| click a bar twice, or press "Open" below the times | draws what is inside of that module |
| press "Close" there | folds it again |
| choose in "Show" | opens all modules to the same depth |

Collectives and what stands out are never folded.

## Limits

- The logs have the order and no times, so every operation is as wide as another, and so is a folded module. [Another run with `torch.profiler`](times.md) has the times.
- After an operation that is not known here, such as one with random numbers, and after messages, `all_to_all` and `reduce_scatter`, values have a `?`. So do pieces of several sizes.
- A piece can also lose its place in the whole, such as in `tril` of some rows, or in `silu` of a part of a sum. What is computed from it has a `?` too, and the page names the line where that happened.
- A `?` can be the only sign of a mistake. If every rank adds the bias before the `all_reduce`, or if the `all_reduce` before a norm is missing, nothing stands out, and the values after it have a `?`.
- Operations at the same line of the program are drawn as one line. If the ranks have cells of different values there, each value stands by itself.
- One page is for one run, with at most 25000 lines.
- What is computed outside of every module, such as a backward pass, is not folded.
- Texts of errors are shown without the folders of the files in them. Other text, such as names, is shown as the logs have it.
- A folder with `rank0.log` and with a model or a plan is refused: put the logs into a folder of their own.
