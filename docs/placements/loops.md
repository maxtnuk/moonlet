# Write layers as a loop

With `--loops`, a `repeat` is written once, as a loop ([SPEC 1.7](../../SPEC.md#17-loops-provisional)), and the file is shorter. There are three kinds, and a file can have all of them:

| `repeat` over | The line in the file | The tools |
|---|---|---|
| layers | `loop l:4 carry x@l=x → …` | accept it everywhere, and write it out again where they need to |
| tokens, if only the last value is used | the same with a counter, `S@l.count=…` | the same |
| tokens, with a value for each of them | the same with a counter, and results in pieces, `{tok:5/l, …}` | `moonlet build` and `moonlet-cost` refuse it, as *a loop over pieces*. All other commands accept it |

So for executables or estimated times of a model that returns something for each token, compile it without `--loops`. No option writes only the layers as a loop. Two files from the same model can be [compared](../comparing/plans.md).

## Over layers

The layers have to be on the same devices. A placement that divides them over nodes gives one loop per node, with a `send` between them:

```text
chip:lp2: loop l:1..2 carry x@l=residual2@0.to1 → residual2@2 : {tok:4, hidden:16} f32 ^ @node:1  after(ib:sd1@0, chip:ld3, chip:ld4)
```

Each round loads its own weights: `load w[layer:4=l, h]` reads layer `l` of the file `w.npy`. The files are the same with and without `--loops`. Written out again, which `moonlet split` does first, these are the same lines as without the option. Layers are written one by one, with a warning that says why, if a layer gives back what it gets, or if two `repeat`s read the same stack of weights. Layers that the logical file writes out one by one stay as they are.

## Over tokens

A `repeat` over tokens reads its entries of values that are computed, and can give a value for each of them. For that, the loop counts its rounds:

```text
chip:lp1: loop l:5 carry s@l=s, s@l.count=last.start → last : {h:2} f32 ^, last.end : {} i32 ^, all : {tok:5, h:2} f32 ^  after(…)
  chip:e1@l: lookup last_mul[tok, h], s@l.count[] axis=tok → x@l : {h:2} f32 ^
  …
  chip:e5@l: mul last.ones1[tok/l], step_2@l[h] → step_2@l.all1 : {tok:5/l, h:2} f32  after(chip:e3@l)
  yield s_2@l, s@l.next, step_2@l.all1
```

`last.ones1` is 1 everywhere, and the product with it only adds the axis `tok`. The other axes can be divided.

- **No such loop** is written if `tok` is divided. If the `repeat` reads a weight of a group, as in `repeat step over tok (S ; p.x)`, the tokens are written one by one, and a warning says so.
- **A loop with a value for each token is not written out again:** `moonlet split` leaves it in the program of every device. The compiler compares it with the rounds written out, so with very many rounds (more than 100000 lines) a warning says that it was not compared.

## Rounds that overlap

A loop over [pieces](in-pieces.md) can say that its rounds overlap: `loop i:32 ahead=2` ([SPEC 1.7](../../SPEC.md#17-loops-provisional)). Then two more rounds can begin before one is over, and [`moonlet run --overlap`](../commands/run.md) computes them while it communicates. The compiler does not write `ahead` yet, so it has to be added to the plan. As many as there are communications in a round are usually enough. `moonlet check --memory` counts what is there then, and `moonlet show` does not accept such a loop yet.
