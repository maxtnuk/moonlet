# Compute in pieces, one after the other

A line of a placement divides an axis over devices. With `time` in the place of the level, it is divided over time: every device computes one piece, then the next one. In Python this is one more key, with the number of pieces: `{"chip": "ffn", "time": "tok:2"}`. In a file: `time: tok:2`. There can be one.

## Find a good number of pieces

A device can compute one piece while another is on its way. [`estimate`](../cost/estimate.md) shows how much that saves. A whole file:

```python
"""Into how many pieces two chips cut the tokens, so that they compute while other pieces are on their way. Nothing is run."""

from moonlet.cost import Hardware, estimate
from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

# made-up numbers: measure those of your hardware
HARDWARE = Hardware(muls_per_s=1e14, memory_bytes_per_s=2e12, latency={"pcie": 5e-6})


def two_layers[tok, hidden, ffn](
    x: {tok, hidden}, u1: {hidden, ffn}, d1: {ffn, hidden}, u2: {hidden, ffn}, d2: {ffn, hidden}
) -> {tok, hidden}:
    h = dot(silu(dot(x, u1, over=hidden)), d1, over=ffn)
    return dot(silu(dot(h, u2, over=hidden)), d2, over=ffn)


if __name__ == "__main__":
    model = build(two_layers, {"tok": 4096, "hidden": 1024, "ffn": 4096})
    p = Placement(model, Topology("chip").group("node", 2, "pcie", bw=128), {"chip": "ffn"})
    print("pieces  one by one  overlapped  hidden")
    for n in (1, 2, 4, 8, 16, 32):
        q = p | {"time": f"tok:{n}"} if n > 1 else p
        e = estimate(compile(q), HARDWARE, loaded=True)
        print(f"{n:6}  {e.seconds * 1e6:7.0f} µs  {e.overlapped * 1e6:7.0f} µs  {e.hidden:6.0%}")
```

It prints:

<!-- run: python crates/frontend/python/examples/pieces.py -->
```console
pieces  one by one  overlapped  hidden
     1      683 µs      683 µs      0%
     2      726 µs      515 µs     75%
     4      746 µs      482 µs     88%
     8      786 µs      466 µs     94%
    16      892 µs      483 µs     97%
    32     1320 µs      747 µs     98%
```

More pieces hide more of the communication, but each one costs the latency of the link again, a `cut`, and the time to begin its operations. So `hidden` still grows when the time no longer gets shorter: compare `overlapped`.

`seconds` is the time on devices that do one line after the other, as those of `start` and `moonlet run` do. For them, pieces only cost time. `moonlet run` does both at once with [`--overlap`](../commands/run.md).

## What the devices do

These lines of a plan cut `x` into two pieces, compute `.i0` and `.i1`, and join them:

<!-- run:
cp -r crates/compiler/compile/examples placements && cd placements
printf 'place mlp on G:\n  chip: ffn\n  time: tok:2\n' > mlp/in-pieces.place.moonlet
{ moonlet compile mlp --topo one-node --place in-pieces -o - | grep -E 'cut|_i|join'; } 2>&1 | tail -n +2
-->
```console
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

Two larger layers, whole and in four pieces. The times are estimated from the [speeds of a real GPU](../benchmarks/one-device.md#one-gpu), whose chips are joined by PCIe:

<!-- run: moonlet show ../examples/pieces --place whole --place four --html pieces.html --constants ../crates/compiler/cost/rtx-4060-ti.constants 2>&1 | diff - <(printf '%s\n' '../examples/pieces: model net, topology two-chips, placement whole' '../examples/pieces: model net, topology two-chips, placement four' 'pieces.html: open it in a browser') -->

<!-- page: pieces.html -->

- **0.25 ms**: `pcie:ar1_i0@0` adds piece 0, while `chip:m1_i1@0` computes piece 1.
- **0.95 ms**: without pieces, the chips wait for `pcie:ar1@0`.
- **1.78 ms**: with four pieces, the chips wait only for the last one, `pcie:ar1_i3@1`.

In every turn, a piece moves on by one communication, so about as many are begun at a time as one has communications.

On a real GPU, with copies over PCIe [in place of the second chip](../benchmarks/one-device.md#one-gpu):

| | measured | estimated |
|---|---|---|
| without the line | 2.39 ms | 2.32 ms |
| `time: tok:4` | 1.97 ms, 18 % sooner | 1.87 ms |
| `time: tok:8` | 2.23 ms, 7 % sooner | 1.90 ms |

On [two real GPUs](../benchmarks/communication.md#communicate-while-computing), larger layers were up to 37 % sooner.

The plan is [compared with the model](../commands/compile.md#the-result-is-compared-with-the-model). If `flatten` puts the axis together with another one, that cannot be told yet, and there is a warning. With `--loops` it can. `moonlet same <plan> <plan> --random 1` compares two plans by running them.

## To need less memory

With `--loops`, the pieces are the rounds of a [loop](loops.md), and only one of them is in memory. What is put together after the loop is there as a whole. A round is over before the next one begins, unless [they overlap](loops.md#rounds-that-overlap): `time: tok:2 ahead=1`. The same layer:

<!-- run: moonlet compile mlp --topo one-node --place in-pieces --loops -o - 2> /dev/null | sed -n '/lp1/,$p' -->
```console
  chip:lp1: loop i:2 → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:m1: matmul x[tok/i, hidden], p_up[hidden, ffn/chip] contract=hidden → up : {tok:8/i, ffn:16/chip} f32
    chip:e1: silu up[tok/i, ffn/chip] → silu : {tok:8/i, ffn:16/chip} f32  after(chip:m1)
    chip:m2: matmul silu[tok/i, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p : {tok:8/i, hidden:6} f32 +chip  after(chip:e1)
    nvswitch:ar1: all_reduce down.p group=chip op=sum order=[0 1] → down : {tok:8/i, hidden:6} f32 ^  after(chip:m2)
    chip:e2: add x[tok/i, hidden], down[tok/i, hidden] → mlp.i : {tok:8/i, hidden:6} f32 ^  after(nvswitch:ar1)
    yield mlp.i
  return mlp
```

`moonlet build` does not accept such a loop yet.

## Where the pieces are put together

As for axes that are divided over devices:

- What does not mix the entries of the axis is done for each piece.
- Before an instruction that needs all of the axis, such as `softmax` over it, the pieces are put together. After it, they are cut again.
- If the axis is summed away, the sums of the pieces are added. The last digits can then differ, because the order of the additions does. Without such a sum, every bit is as without the line.
- If the chips have pieces of the same axis, each of them divides its own: `chip: tok` and `time: tok:8`.
- In attention, `k` and `v` of all tokens are needed for each of them, so the pieces are put together in every layer.

If a size does not come out even, some pieces have one entry more. The rounds of a loop all have the same size, so there the axis is padded. If the chips have padded it already, or if [its size is known only when the program starts](../models/open-sizes.md), only a loop is possible, and the compiler says so.

Try it: `python crates/frontend/python/examples/pieces.py`, [the whole file](../../crates/frontend/python/examples/pieces.py)
