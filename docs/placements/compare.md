# Compare what two placements send

Which placement sends less, and over which link? If you changed a *plan* by hand and want to know whether it still computes the same, see [Compare two plans by running them](../comparing/plans.md).

Here a small model is placed on four cores on two boards. The link between the boards is slow. Each board takes half of `tok`, and each of its cores half of `ffn` ([a picture of two levels](levels.md)):

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ cat rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile . --topo rack --place rack
.: model mlp, topology rack, placement rack
output/rack.system.moonlet
$ moonlet show output/rack.system.moonlet
output/rack.system.moonlet: 4 devices, all do the same

         devices 0-3
load     3 values, 320
compute  3: matmul ×2, silu
ar1      all_reduce mlp.s  tok:4(8) hidden:4, 64  among 0 1, 2 3
ag1      all_gather mlp  tok:8 hidden:4, gives 64, holds 128  among 0 2, 1 3
return   mlp

in all   bus ×1, gives 64, makes 64  cable ×1, gives 64, makes 128
held     448, at m1
```

All numbers are bytes. On [two chips](../getting-started.md#5-what-each-device-does), the same model needs only one exchange. Here are two. The `all_reduce` stays on a board. Only the `all_gather` uses the slow `cable`, because each board has half of the result: a core gives its 64 bytes and has 128 after it, its own 64 included. So for the four cores together, 4 × 64 = 256 bytes go into the cables. The two cores of a board share its cable: `bw` is the speed of one cable in one direction, and not that of each core.

In an `all_reduce` between two devices, each sends its whole value once, the bytes that it `gives`. With more devices it depends on the algorithm, and [`moonlet-cost`](../cost.md) has the formulas.

## Another placement

Without the line `board: tok`, nothing crosses the cable:

```console
$ sed '/board: tok/d' rack.place.moonlet > cores.place.moonlet
$ moonlet compile . --topo rack --place cores
.: model mlp, topology rack, placement cores
output/cores.rack.system.moonlet
$ moonlet show output/cores.rack.system.moonlet | grep -E 'load|in all|held'
load     3 values, 384
in all   bus ×1, gives 128, makes 128
held     640, at m1
```

```console
$ moonlet show output/rack.system.moonlet output/cores.rack.system.moonlet --html compare.html
compare.html: open it in a browser
```

<!-- page: compare.html at step 5 -->

- **step 1**: `core:m1` reads half of the tokens in the first plan. In the second one, it reads all of them, and both boards compute the same.
- **step 5**: `cable:ag1` joins the halves of the two boards. The second plan has nothing left to do.

Both compute the same, here for three sets of random inputs:

```console
$ moonlet same output/rack.system.moonlet output/cores.rack.system.moonlet --random 1,2,3 | grep ^seed
seed 1: looks equal
seed 2: looks equal
seed 3: looks equal
```

**But fewer bytes can mean more work.** A level that no line names repeats it: now both boards compute all of `tok`. `moonlet show` does not count that. [`moonlet-cost --facts`](../../crates/compiler/cost/README.md) does: a core has 512 multiplications instead of 256.

## What else to look at

If the next step can work with the halves, the last exchange is not needed. A line in the placement [keeps the result divided](divided-results.md).

- [`moonlet show`](../plan/why.md) with the name of a line says why a line communicates, and which line of the placement asked for it.
- [`moonlet-cost`](../cost.md) estimates times from the bytes, with numbers for your hardware that you supply.
- Moonlet does not say which placement is better. You decide that.
- [`moonlet run --times`](../running/times.md) measures how long each line takes on this computer, which is not the hardware of the topology.
