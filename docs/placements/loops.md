# Write layers as a loop

> **Provisional:** loops in a plan [may change or go away](../../SPEC-PROVISIONAL.md#4-loops).

With `moonlet compile --loops`, a `repeat` is written once, as a loop, and the file is shorter. Python has no such option yet: save the model and the placement [as files](../files.md) for it. There are three kinds:

| `repeat` over | The line in the file | The tools |
|---|---|---|
| layers | `loop l:4 carry x@l=x → …` | accept it everywhere, and write it out again where they need to |
| tokens, if only the last value is used | the same with a counter, `S@l.count=…` | the same |
| tokens, with a value for each of them | the same with a counter, and results in pieces, `{tok:5/l, …}` | `moonlet build` refuses it, as *a loop over pieces*. All other commands accept it |

So for executables of a model that returns something for each token, compile it without `--loops`. No option writes only the layers as a loop. Two files from the same model can be [compared](../commands/same-plans.md).

## Over layers

The layers have to be on the same devices. A placement that divides them over nodes gives one loop per node, with a `send` between them:

```text
chip:lp2: loop l:1..2 carry x@l=residual2@0.to1 → residual2@2 : {tok:4, hidden:16} f32 ^chip @node:1  after(ib:sd1@0, chip:ld3, chip:ld4)
```

Each round loads its own weights: `load w[layer:4=l, h]` reads layer `l` of the file `w.npy`. The files are the same with and without `--loops`. Written out again, which `moonlet split` does first, these are the same lines as without the option. Layers are written one by one, with a warning that says why, if a layer gives back what it gets, or if two `repeat`s read the same stack of weights.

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

The rounds of a loop over [pieces](in-pieces.md) are done one after the other, with nothing computed while they communicate. The compiler warns about it, here for `time: tok:4`:

<!-- run:
cp -r crates/compiler/compile/examples overlapping && cd overlapping
printf 'place mlp on G:\n  chip: ffn\n  time: tok:4\n' > mlp/rounds.place.moonlet
moonlet compile mlp --topo one-node --place rounds --loops -o - 2>&1 | grep -E 'loop|help|warning'
-->
```console
mlp/rounds.place.moonlet:3:9: warning: the rounds of `tok` do not overlap, so nothing is computed while a round communicates
  help: write `time: tok:4 ahead=1`, because a round communicates once
  help: if they are not to overlap, write `time: tok:4 ahead=0`, and nothing is said
  chip:lp1: loop i:4 → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
```

With `time: tok:4 ahead=1`, one more round can begin before one is over:

<!-- run:
sed -i 's/tok:4/tok:4 ahead=1/' mlp/rounds.place.moonlet
{ moonlet compile mlp --topo one-node --place rounds --loops -o - | grep loop; } 2>&1 | tail -n +2
-->
```console
  chip:lp1: loop i:4 ahead=1 → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
```

- **How many?** As many as there are communications in a row in a round: here one, and for two layers of an MLP two. The compiler says it if the placement does not. It never chooses by itself, because more rounds need more memory.
- **None?** Write `ahead=0`. The plan is the same, and there is no warning.
- [`moonlet run --overlap`](../commands/run.md) computes one round while another one communicates. Without `--overlap`, the plan gives the same values, round by round.
- **How much is hidden?** [`moonlet-cost`](../cost/overlap.md) says it for the speeds of your devices.
- `moonlet check --memory` counts what is in the memories then, and [`moonlet show`](../commands/show.md#what-the-tables-say) names it: `q 2×64` is the `q` of two rounds.
- Without `--loops`, and in Python, the pieces are written out. They can overlap whatever `ahead` says, and a warning says that it changes nothing.

Larger layers: round by round (`ahead=0`), with `ahead=2`, and written out, without `--loops`. The times are estimated from the [speeds of a real GPU](../benchmarks/one-device.md#one-gpu):

<!-- run:
cp -r ../examples/pieces net
printf 'place net on G:\n  chip: ffn\n  time: tok:4 ahead=0\n' > net/zero.place.moonlet
printf 'place net on G:\n  chip: ffn\n  time: tok:4 ahead=2\n' > net/two.place.moonlet
moonlet compile net --place zero --loops -o one-by-one.system.moonlet 2>&1 | diff - <(printf '%s\n' 'net: model net, topology two-chips, placement zero')
moonlet compile net --place two --loops -o ahead.system.moonlet 2>&1 | diff - <(printf '%s\n' 'net: model net, topology two-chips, placement two')
moonlet compile net --place four -o written-out.system.moonlet 2>&1 | diff - <(printf '%s\n' 'net: model net, topology two-chips, placement four')
moonlet show one-by-one.system.moonlet ahead.system.moonlet written-out.system.moonlet --html rounds.html --constants ../crates/compiler/cost/rtx-4060-ti.constants 2>&1 | diff - <(printf '%s\n' 'rounds.html: open it in a browser')
-->

<!-- page: rounds.html -->

- **0.25 ms**: `pcie:ar1@0` adds round 0. In the second plan, the chips compute `chip:m1@0` of round 1 meanwhile. In the first one they wait.
- **1.31 ms**: written out, `pcie:ar1_i3@0` of layer 0 is on its way while the chips compute `chip:m1_i2@1` of layer 1. A loop has to end before the next one begins.

The plan says `ahead` too, as `loop i:4 ahead=1`. The exact order is in [SPEC-PROVISIONAL 4](../../SPEC-PROVISIONAL.md#4-loops).
