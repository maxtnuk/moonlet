# Read a plan

A plan says what every device computes, which piece of each value it has, and where the devices communicate. `placement.compile()` makes it. You need not read it to run it. Look at it if you want to know what the devices really do.

This is the plan for the model of [Getting started](getting-started.md) with another axis, so that each chip computes half of the tokens:

```python
placement = Placement(model, chips, {"chip": "tok"})
```

<!-- run:
cp crates/frontend/python/examples/small_mlp.py .
sed 's/"chip": "ffn"/"chip": "tok"/; s/mlp.html/tokens.html/' small_mlp.py > tokens.py
python tokens.py | tail -n 1 | diff - <(echo "(8, 4) True")
-->

`plan.show("tokens.html")` draws it:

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

## Without a browser

`print(plan)` says in a few lines which piece each device has, what it computes and what it sends. Here for the placement of Getting started, which divides `ffn`:

<!-- run: python -c 'from small_mlp import placement; print(placement.compile())' -->
```console
2 chips, all do the same
  each has   x: tok 8, hidden 4, f32
             up: hidden 4, ffn 8 of 16, f32
             down: ffn 8 of 16, hidden 4, f32
  computes   dot, silu, dot
  sends      all_reduce of mlp, 128 bytes
```

`f32` is the [element type](models/types.md), also if the model says none. The bytes are the size of the value, and not what goes over a link. `×3` means three times, such as once in each layer. Devices that do something else have lines of their own. `p.layers.up, layers 0-2 of 6` are the weights of [three layers](placements/pipeline.md#divide-inside-of-each-node-too) of the six in the plan, and `the dot with p.layers.down` is a product without a name of its own. This summary is for people and can change with every version, so let a program read [`plan.text`](files/plan.md).

## The names

- **Yours stay:** `x`, `up` and `wide` are called as in the model.
- **The result** has the name of the function, `mlp`.
- **A value without a name** gets one from the text around it. `silu(dot(…))` in the line of `wide` makes a `wide_dot` first.
- **An ending** is added if a value is there in several forms: `mlp.p` is a part of the sum for `mlp`, `mlp.s` a piece of it, and `x.whole1` an `x` that was gathered. A value that is only there in pieces has no ending, such as `wide`. The page of a plan leaves the endings out.

## Next

What a device can have of a value: [a piece, a part of a sum, or the whole](plan/states.md). [See a plan in a browser](plan/page.md) explains the picture.

`print(plan.text)` shows all lines, and `plan.save("mlp.system.moonlet")` writes them to a file, which you can [change by hand](plan/change.md). The other texts are in [The files behind a plan](files.md).
