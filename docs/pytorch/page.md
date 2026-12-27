# Draw what your PyTorch code did

`show` draws a recording. It needs no model, no placement and no plan, only the folder that [`Recorder`](record.md) wrote:

```python
from moonlet.view import show
show("examples/followed/twice", "run.html")
```

<!-- run:
python -c '
from moonlet.view import show
show("examples/followed/twice", "run.html")'
-->

<!-- page: run.html at step 3 -->

At **step 2**, `matmul.py:25` adds the parts of the two ranks. At **step 3**, `matmul.py:27` adds the sum once more.

The page works like [that of a plan](../plan/page.md): when each rank does what, which piece of every value it has, and the shapes of every product. Two parts are new and stand at the top.

## What stands out

This program adds up its result twice. The page says so, with the line of the Python file:

```text,wrap
! matmul.py:27: `all_reduce` adds 2 copies of the same cells, so its result is 2 times what one rank gave (ranks 0 1)
if the pieces of W and x begin where the recording says
```

The second line is what this depends on. A click leads to the step, which has a frame and a `!` in the times. The page opens there. Other things that stand out:

- a collective that gathers the same cells from every rank, or the pieces in the wrong order
- a collective to which some rank never comes, or where calls meet that do not fit
- a result that is read before `wait()`
- results that are parts of one sum, which nothing adds up
- two ranks that say they have the same cells of an input, and wrote others with `cells=True`

**An empty list does not mean that the run is right.** A wrong scale or a missing `silu` looks like any other program. A `?` can be [the only sign](../limits/page.md#values-with-a-) of a mistake. Only [`plan.follow`](answers.md) compares a run with what you wanted.

## Say where the pieces are

Without a plan, only the program can say which cells of a weight a rank has:

```text
rec.input("gate", gate, start=[8 * rank, 0], whole=[16, 4], axes=["ffn", "hidden"])
```

| You write | The page shows |
|---|---|
| nothing | the shape on one rank, with a dashed frame and `?`, and so for all that is computed from it |
| `start=` | the piece in the whole. How large that is, is taken from the pieces of all ranks |
| `whole=` | the same, and a piece that no rank has is seen to be missing |
| `axes=` | the names of the axes, instead of `gate.0` and `gate.1` |

A `DTensor` says all but the names by itself. The other part at the top lists what the recording does not say.

## Open and close modules

With `Recorder(folder, model)`, the recording names the modules of the model. A page with more than 40 bars then opens with one bar for what a layer computes between two collectives:

| You do | The page |
|---|---|
| click a bar twice, or press "Open" below the times | draws what is inside of that module |
| press "Close" there | folds it again |
| choose in "Show" | opens all modules to the same depth |

Collectives and what stands out are never folded.

What a page cannot show is under [Limits](../limits/page.md#a-run-in-pytorch).
