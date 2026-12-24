# Read the answer of moonlet follow

`moonlet follow` compares the logs of a run with a plan, here in the example `llama-mlp`:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ moonlet compile two-chips.place.moonlet -o plan.system.moonlet
$ moonlet follow plan.system.moonlet logs/right --inputs inputs
matches
$ moonlet follow plan.system.moonlet logs/no-reduce --inputs inputs
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

The lines below the answer say which ranks, and where in your file. The messages call the plan *the system*, as the name of the file does.

| Answer | What it means | Exit code |
|---|---|---|
| `matches` | Each rank computed what the plan says, with the communication of the plan | 0 |
| `matches, if …` | The same, but on a condition: the numbers of the inputs, or a function that nobody has compared | 1 |
| `different` | There is evidence that a rank does something else | 1 |
| `looks equal` | Something is not known, or not done as in the plan. With a few random inputs the results are the same, which is no proof | 1 |
| `unclear` | It cannot say, and names the reason. Your program can still be right | 1 |

The exit code is 2 for wrong usage, or a file that cannot be opened.

## After matches with a condition

- **`if the inputs have the cells that …`:** a log alone does not show whether a rank has the right piece of a weight. [`--inputs`](weights.md) compares them.
- **`if f is what g computes`:** the program said with [`ops=`](function.md) that its function `g` stands for `f`. Compare that function alone. `--inputs` does not change this condition.

A `note` is no mistake: it says, for example, that an exchange was done in [another way](exchanges.md#an-exchange-of-another-kind), that there was a [`broadcast`](broadcast.md) more, or that a log does not show in which order a library adds.

## After different

Look at the first line that is named, and at those before it: the mistake can be some lines earlier. Evidence is a cell of a result that differs, another shape, an exchange that is missing or that the plan does not have, or a wrong number. An operation that the plan does not have is no evidence by itself.

If your code is right and the plan is not what you meant, change the model or the placement. `moonlet show plan.system.moonlet nvswitch:ar1` says [why a line is there](../plan/why.md).

## After looks equal or unclear

The line that is named need not be wrong. It is where the comparison stopped.

- **Write the model as your code computes it.** If the code has `x @ (a + b)` and the model `x *[hidden] a + x *[hidden] b`, the answer is `looks equal`, and names the `all_reduce` after it. With `x *[hidden] (a + b)` in the model, it is `matches`. Then make the plan again.
- **Write the step in your code in a form that is known.** Here is [the list](known.md).
- **Take a function for one instruction** if it computes the same in [quite another form](function.md).
- **Name the inputs and their axes,** if the answer [asks for that](names.md).
- **Call an exchange on `y.contiguous()`,** if the answer says that a tensor is not contiguous. [Without it](exchanges.md#tensors-that-are-not-contiguous), the numbers can be wrong.

There are [more reasons for an unclear answer](unclear.md).

`looks equal` does not see a very small eps. Large tensors are not computed, nor a run that reads a number of an input with `.item()`. A log does not show `.tolist()`, so a program that decides something with it can be judged wrongly.

How the answers are found is in the [README of moonlet-follow](../../crates/compiler/follow/README.md#the-answers).

Next: [Check the pieces of the weights](weights.md).
