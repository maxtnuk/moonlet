# Keep a result divided

The pieces of a returned value are gathered, unless a line keeps them.

A gathered cache would be cut again in the next run. `chip: k.kv` for a returned value `k` says that the chips keep their pieces of `kv`:

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ cat cache/cache.logical.moonlet
step(q : {kv:4, h:8}, kc : {kv, h}):
  kc = kc + q
  y = silu(kc)
  return y, kc
$ cat cache/cache.place.moonlet
place step on G:
  chip: kv
  chip: kc.new.kv
$ moonlet compile cache -o - | sed -n '/^program/,$p'
cache: model cache, topology one-node, placement cache
program
  chip:ld1: load q ← ext → q : {kv:4/chip, h:8} f32
  chip:ld2: load kc ← ext → kc : {kv:4/chip, h:8} f32
  chip:e1: add kc[kv/chip, h], q[kv/chip, h] → kc.new : {kv:4/chip, h:8} f32  after(chip:ld2, chip:ld1)
  chip:e2: silu kc.new[kv/chip, h] → y.s : {kv:4/chip, h:8} f32  after(chip:e1)
  nvswitch:ag1: all_gather y.s group=chip axis=kv order=[0 1] → y : {kv:4, h:8} f32 ^  after(chip:e2)
  return y, kc.new
```

```console
$ moonlet show cache --html divided.html
cache: model cache, topology one-node, placement cache
divided.html: open it in a browser
```

<!-- page: divided.html at step 3 -->

- **step 1**: `chip:e1` makes `kc.new`, on each chip the piece `kv:4/chip`.
- **step 3**: `nvswitch:ag1` gathers `y`, and only `y`. The pieces of the cache stay where they are.

More about the line:

- **Which name?** After `return y`, also of a single value, it is `y`. After a formula, `return x + y`, it is the name of the function: `chip: step.kv`. The result itself is always [called like the function](names.md) if it is the only one.
- `kc.new` is the result that is [called like the input](names.md) `kc`. `chip: kc.kv` divides the input.
- The line divides nothing. If `kv` of the result is not divided over exactly these levels, the compiler stops. All other axes are gathered.
- `moonlet run` writes the pieces and also puts them together in `kc.new.npy`. Rename that file, and it is the next input. If the axis is padded, the file has the padding too, and is the next input as it is: the program pads this input by itself, and refuses a file whose added cells are not 0. This is not so for an axis with an upper bound: there a longer file is a longer input, so cut the padding off.
