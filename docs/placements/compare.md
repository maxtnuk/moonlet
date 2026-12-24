# Compare two placements

Here a small model is placed on four cores on two boards. The link between the boards is slow. Each board takes half of `tok`, and each of its cores half of `ffn`:

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ tail -n 3 rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile rack.place.moonlet -o rack.system.moonlet
$ moonlet show rack.system.moonlet
rack.system.moonlet: 4 devices, all do the same

         devices 0-3
load     3 values, 320
compute  3: matmul ×2, silu
ar1      all_reduce mlp.s  tok:4(8) hidden:4, 64  among 0 1, 2 3
ag1      all_gather mlp  tok:8 hidden:4, gives 64, gets 128  among 0 2, 1 3
return   mlp

in all   bus ×1, gives 64, gets 64  cable ×1, gives 64, gets 128
held     448, at m1
```

On [two chips](../getting-started.md#5-what-each-device-does), the same model needs only one exchange. Here are two. The `all_reduce` stays on a board. Only the `all_gather` uses the slow `cable`, because each board has half of the result: a core gives its 64 bytes and has 128 after it, its own 64 included. So for the four cores together, 4 × 64 = 256 bytes go into the cables. The two cores of a board share its cable: `bw` is the speed of one cable in one direction, and not that of each core.

In an `all_reduce` between two devices, each sends its whole value once, the bytes that it `gives`. With more devices it depends on the algorithm, and [`moonlet-cost`](../../crates/compiler/cost/README.md) has the formulas.

If the next step can work with the halves, the last exchange is not needed. A line in the placement [keeps the result divided](divided-results.md).

- [`moonlet show`](../plan/why.md) with the name of a line says why a line communicates, and which line of the placement asked for it.
- [`moonlet-cost`](../../crates/compiler/cost/README.md) estimates times from the bytes, with numbers for your hardware that you supply.
- Moonlet does not say which placement is better. You decide that.
- [`moonlet run --times`](../running/times.md) measures how long each line takes on this computer, which is not the hardware of the topology.
