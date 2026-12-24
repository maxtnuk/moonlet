# Read a plan

A plan says what every device computes, which piece of each value it has, and where the devices communicate. `compile` makes it. You need not read it to run it. Look at it if you want to know what the devices really do:

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ sed 's/"chip": "ffn"/"chip": "tok"/; s/mlp.html/tokens.html/' small_mlp.py > tokens.py
$ python tokens.py
(8, 4) True
```

This is the model of [Getting started](getting-started.md) with another axis: each chip computes half of the tokens. `plan.show` has drawn the plan:

<!-- page: tokens.html at step 3 -->

- **step 1**: a `matmul`, the first product of the model. Each chip reads its half of `x`, and all of `up`, which has no tokens.
- **step 3**: the second `matmul`. No sum goes over the tokens, so each chip makes a finished half of the result.
- **step 4**: an `all_gather` joins the halves, and both chips have the whole `mlp`.

## What is in it

A plan is a list of lines, and each line is one step of some devices:

| A line | Such as |
|---|---|
| loads an input | each chip loads its half of `x` |
| computes | `matmul` for `dot`, `silu`, `add`. A device does this alone, with what it has |
| communicates | `all_reduce` and `all_gather`, between devices that are joined by a link |

A line begins when all that it reads is there. The steps in the picture count from the first line that computes or communicates, because loading takes no time there. In the picture, a hatched bar is a device that waits for others.

## The names

- **Yours stay:** `x`, `up` and `wide` are called as in the model.
- **The result** has the name of the function, `mlp`.
- **A value without a name** gets one from the text around it. `silu(dot(…))` in the line of `wide` makes a `wide_dot` first.
- **An ending** is added if a value is there in several forms: `mlp.p` is a part of the sum for `mlp`, `mlp.s` a piece of it, and `x.whole1` an `x` that was gathered. A value that is only there in pieces has no ending, such as `wide`.

## Next

[States of a value](plan/states.md) is about pieces and parts of a sum. [See a plan in a browser](plan/page.md) explains the picture.

Without a browser, `print(plan.text)` shows all lines. This is a text that people and programs can read and change: [The files behind a plan](files.md).
