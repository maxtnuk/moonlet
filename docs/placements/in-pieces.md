# Compute in pieces, one after the other

A line of a placement divides an axis over devices. With `time` in the place of the level, it is divided over time: every device computes one piece, then the next one.

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ printf 'place mlp on G:\n  chip: ffn\n  time: tok:2\n' > mlp/in-pieces.place.moonlet
```

The number is that of the pieces. There can be one such line. A level with the name `time` stays possible, because a line about a level has no number after its axis.

## To compute while another piece is on its way

With two pieces, a chip computes the second one while the sum of the first one is on its way:

```console
$ moonlet compile mlp --topo one-node --place in-pieces -o - | grep -E 'cut|_i|join'
mlp: model mlp, topology one-node, placement in-pieces
  chip:e3: cut x[tok, hidden] tok→tok_i:4 from=0 → x.i0 : {tok_i:4, hidden:6} f32 ^  after(chip:ld1)
  chip:m1_i0: matmul x.i0[tok_i, hidden], p_up[hidden, ffn/chip] contract=hidden → up.i0 : {tok_i:4, ffn:16/chip} f32  after(chip:e3, chip:ld2)
  chip:e1_i0: silu up.i0[tok_i, ffn/chip] → silu.i0 : {tok_i:4, ffn:16/chip} f32  after(chip:m1_i0)
  chip:m2_i0: matmul silu.i0[tok_i, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p.i0 : {tok_i:4, hidden:6} f32 +chip  after(chip:e1_i0, chip:ld3)
  nvswitch:ar1_i0: all_reduce down.p.i0 group=chip op=sum order=[0 1] → down.i0 : {tok_i:4, hidden:6} f32 ^  after(chip:m2_i0)
  chip:e4: cut x[tok, hidden] tok→tok_i:4 from=4 → x.i1 : {tok_i:4, hidden:6} f32 ^  after(chip:ld1)
  chip:m1_i1: matmul x.i1[tok_i, hidden], p_up[hidden, ffn/chip] contract=hidden → up.i1 : {tok_i:4, ffn:16/chip} f32  after(chip:e4, chip:ld2)
  chip:e1_i1: silu up.i1[tok_i, ffn/chip] → silu.i1 : {tok_i:4, ffn:16/chip} f32  after(chip:m1_i1)
  chip:m2_i1: matmul silu.i1[tok_i, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p.i1 : {tok_i:4, hidden:6} f32 +chip  after(chip:e1_i1, chip:ld3)
  nvswitch:ar1_i1: all_reduce down.p.i1 group=chip op=sum order=[0 1] → down.i1 : {tok_i:4, hidden:6} f32 ^  after(chip:m2_i1)
  chip:e2_i0: add x.i0[tok_i, hidden], down.i0[tok_i, hidden] → mlp.i0 : {tok_i:4, hidden:6} f32 ^  after(chip:e3, nvswitch:ar1_i0)
  chip:e2_i1: add x.i1[tok_i, hidden], down.i1[tok_i, hidden] → mlp.i1 : {tok_i:4, hidden:6} f32 ^  after(chip:e4, nvswitch:ar1_i1)
  chip:e5: join mlp.i0[tok_i, hidden], mlp.i1[tok_i, hidden] tok_i,tok_i→tok → mlp : {tok:8, hidden:6} f32 ^  after(chip:e2_i0, chip:e2_i1)
```

Two larger layers, whole and in four pieces, with times from [made-up speeds](../cost.md#the-constants), not measured:

```console
$ moonlet show ../examples/pieces --place whole --place four --html pieces.html --constants ../crates/compiler/cost/example.constants
../examples/pieces: model net, topology two-chips, placement whole
../examples/pieces: model net, topology two-chips, placement four
pieces.html: open it in a browser
```

<!-- page: pieces.html -->

- **18 µs**: `nvswitch:ar1_i0@0` adds piece 0, while `chip:m1_i1@0` computes piece 1.
- **60 µs**: without pieces, the chips wait for `nvswitch:ar1@0`.
- **126 µs**: with four pieces, the chips wait only for the last one, `nvswitch:ar1_i3@1`.

The lines are in the order in which they are done. A piece moves on by one communication in every turn, so about as many are begun at a time as there are communications on the way of one. More pieces are not always better: each of them pays the latency of the link again. [An example in Python](../python/pieces.md) looks for a good number.

Devices that do one line after the other gain nothing from it. Those of `moonlet run` do both at once only with [`--overlap`](../commands/run.md). Two of them ran two layers with `chip: ffn` on one computer (1024 tokens, hidden 512, ffn 64). Medians of 8 measurements, on a busy computer, not times of a GPU or a real network:

| | whole run with `--overlap` | hidden communication |
|---|---|---|
| without the line | 35.7 ms | 0 % |
| `time: tok:4` | 28.7 ms | 88 % |
| `time: tok:8` | 25.7 ms | 93 % |

The plan is [compared with the model](../commands/compile.md#the-result-is-compared-with-the-model). If `flatten` puts the axis together with another one, and the pieces are written out, it cannot be told yet whether they are the same: there is a warning, and the plan is written. With `--loops` it can be told. `moonlet same <plan> <plan> --random 1` compares two plans by running them.

## To need less memory

With `--loops`, the pieces are the rounds of a [loop](loops.md), and only one of them is in memory. What is put together after the loop is there as a whole. A round is over before the next one begins, unless [they overlap](loops.md#rounds-that-overlap): `time: tok:2 ahead=1`.

```console
$ moonlet compile mlp --topo one-node --place in-pieces --loops -o - 2> /dev/null | sed -n '/lp1/,$p'
  chip:lp1: loop i:2 → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:m1: matmul x[tok/i, hidden], p_up[hidden, ffn/chip] contract=hidden → up : {tok:8/i, ffn:16/chip} f32
    chip:e1: silu up[tok/i, ffn/chip] → silu : {tok:8/i, ffn:16/chip} f32  after(chip:m1)
    chip:m2: matmul silu[tok/i, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p : {tok:8/i, hidden:6} f32 +chip  after(chip:e1)
    nvswitch:ar1: all_reduce down.p group=chip op=sum order=[0 1] → down : {tok:8/i, hidden:6} f32 ^chip  after(chip:m2)
    chip:e2: add x[tok/i, hidden], down[tok/i, hidden] → mlp.i : {tok:8/i, hidden:6} f32 ^chip  after(nvswitch:ar1)
    yield mlp.i
  return mlp
```

`moonlet build` and `moonlet-cost` do not accept such a loop yet.

## Where the pieces are put together

The rules are those of the axes that are divided over devices, except that nothing has to be sent:

- What does not mix the entries of the axis is done for each piece.
- Before an instruction that needs all of the axis, such as `softmax` over it, the pieces are put together. After it, they are cut again.
- If the axis is summed away, the sums of the pieces are added. The last digits can then differ, because the order of the additions does. Without such a sum, every bit is as without the line.
- If the chips have pieces of the same axis, each of them divides its own: `chip: tok` and `time: tok:8`.
- In attention, `k` and `v` of all tokens are needed for each of them, so the pieces are put together in every layer.

A size that does not come out even is no problem: some pieces have one entry more. The rounds of a loop all have the same size, so there the axis is padded. If the chips have padded it already, or if [its size is known only when the program starts](../models/open-sizes.md), only a loop is possible, and the compiler says so.
