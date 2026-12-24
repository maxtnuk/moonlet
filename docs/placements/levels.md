# Divide over nodes and chips

One axis over the four chips of two nodes:

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ cat levels.logical.moonlet
product(x : {tok:8, h:16}, w : {h, o:4}):
  return x *[h] w
$ tail -n +4 levels.place.moonlet
place product on G:
  node,chip: h
$ moonlet compile levels.place.moonlet | sed -n '/^program/,$p'
program
  chip:ld1: load x ← ext → x : {tok:8, h:16/(node·chip)} f32
  chip:ld2: load w ← ext → w : {h:16/(node·chip), o:4} f32
  chip:m1: matmul x[tok, h/(node·chip)], w[h/(node·chip), o] contract=h → product.p : {tok:8, o:4} f32 +node +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce product.p group=chip op=sum order=[0 1] → product.c1 : {tok:8, o:4} f32 +node ^chip  after(chip:m1)
  ib:ar2: all_reduce product.c1 group=node op=sum order=[0 1] → product : {tok:8, o:4} f32 ^  after(nvswitch:ar1)
  return product
```

Each chip has a quarter of `h`, so its product is a part of the sum over both levels, `+node +chip`. The fast `nvswitch` links add first, and then the slow `ib` links.

## The order

In which order something is added up or gathered, and in which stages, comes from the topology, and `--stop-after divide` gives the reason for each.

- **Sums go from the inside out**: over the chips of a node first, then over the nodes.
- **Stages.** If `edge` lines join some devices of a level with faster links, these make their sums first, and the slower links add up the results. With `nvlink` between the chips 0 and 1 and between 2 and 3, a sum over 4 chips is `group=chip[{0 1}{2 3}]` on `nvlink`, and then `group=chip[{0 2}{1 3}]`. This needs a `bw` on the links. The IR has stages only for all devices of a level, so a sum over a part of it is one step over the link of the level.
- **An axis over several levels** is gathered with the digit that counts least first, so that each step joins neighbouring pieces. If there is a choice between axes, the inner level comes first.
- If the faster links join parts of different sizes, or not in the same way in every node, the compiler stops.
