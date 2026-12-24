# A mixture of experts in three ways

Every token goes through two of eight experts, and the experts are divided over two chips. Three models of this give the same values. What the chips compute and send is not the same, and nothing in the result shows it.

You need `moonlet` ([install](../../docs/install.md)). The commands start in the folder of the repository.

## The three models

All are in [`moe.logical.moonlet`](moe.logical.moonlet), and share the choice of the experts:

```text
shares(x, router):
  return rename(top_softmax(x *[hidden] router, over=route, n=2), route -> expert)
```

Choosing needs the scores of all experts. So their axis has a name of its own, `route`, until the choice is made; dividing `expert` does not divide it. After that, the placement of each model is one line, `chip: expert`.

| Model | What it says |
|---|---|
| `all` | every expert computes every token, and the results are multiplied by the shares, most of which are 0 |
| `chosen` | the instruction `experts` leaves out the experts with the share 0 |
| `fetched` | every token gets the weights of its two experts with a lookup, `p.experts[expert=which]` |

## What the chips do

| Model | pairs of a token and an expert, chip 0, chip 1 | multiplications for them | bytes each chip gives |
|---|---|---|---|
| `all` | 24, 24 | 7488, 7488 | 192 |
| `chosen` | 5, 7 | 1560, 2184 | 192 |
| `fetched` | 12, 12 | 3744, 3744 | 13824 |

- **`all`** computes 48 pairs where 12 are needed. The factor is the number of experts by the number chosen.
- **`chosen`** computes the 12. How they fall on the chips depends on the tokens.
- **`fetched`** computes the 12 on both chips, and the weights travel: for each token two whole experts, instead of one row of the result.

The pairs of `chosen` are what the instruction counts while it runs. The multiplications of the other two are from [`moonlet-cost`](../../docs/cost.md), without those of the router; a pair has 3 × 8 × 12 + 2 × 12 = 312. The multiplications inside `silu` are in none of them. [A test](tests/values.rs) computes the table again.

## Try it

The program of `chosen` has one communication, for the partial sums:

```console
$ moonlet compile examples/moe --place chosen -o chosen.system.moonlet
examples/moe: model moe, topology two-chips, placement chosen
$ moonlet show chosen.system.moonlet
chosen.system.moonlet: 2 devices, all do the same

         devices 0 1
load     5 values, 5056
compute  4: matmul, top_softmax, rename, experts
ar1      all_reduce chosen  tok:6 hidden:8, 192  among 0 1
return   chosen

in all   nvswitch ×1, gives 192, makes 192
held     5280, at e3
```

That of `fetched` has three, for the weights:

```console
$ moonlet compile examples/moe --place fetched -o fetched.system.moonlet
examples/moe: model moe, topology two-chips, placement fetched
$ moonlet show fetched.system.moonlet
fetched.system.moonlet: 2 devices, all do the same

         devices 0 1
load     5 values, 5056
compute  5: matmul, top_softmax, rename, top_k, lookup
ar1      all_reduce e_gate  tok:6 best:2 ffn:12 hidden:8, 4608  among 0 1
compute  1: lookup
ar2      all_reduce e_up  tok:6 best:2 ffn:12 hidden:8, 4608  among 0 1
compute  1: lookup
ar3      all_reduce e_down  tok:6 best:2 hidden:8 ffn:12, 4608  among 0 1
compute  6: matmul ×3, silu, mul ×2
return   fetched

in all   nvswitch ×3, gives 13824, makes 13824
held     18672, at ar3
```

`top_softmax` and `experts` are not instructions of Moonlet. The device program of this example adds them. With `SHOW_WORK` it says what it computed:

```console
$ cargo build -q --manifest-path examples/moe/Cargo.toml --target-dir moe-target
$ moonlet split chosen.system.moonlet -o chosen-parts
chosen-parts: devices.txt p0.prog system.moonlet
$ SHOW_WORK=1 moonlet run chosen-parts --inputs examples/moe/inputs --results out --device-program chip=moe-target/debug/moe 2>&1 | grep ^experts | sort
experts 0 to 3: 5 of 24 pairs of a token and an expert computed
experts 4 to 7: 7 of 24 pairs of a token and an expert computed
```

## The instruction

The model has its definition, and [`src/lib.rs`](src/lib.rs) its computation:

```text
op experts share{*, over}, x{*, hid}, gate{over, wide, hid}, up{over, wide, hid}, down{over, hid, wide} -> {*, hid} sum over, sum wide, whole hid
```

`sum over` says that a chip with some of the experts has a part of the sum, and `sum wide` the same for a chip with a part of `ffn`. From this the compiler knows that an `all_reduce` is needed, and the test compares the definition with the computation ([how](../../docs/extending.md)).

The price: the formula of an expert is now in Rust and not in the model. `moonlet same` and `moonlet follow` cannot look inside, and `whole hid` means that `hidden` cannot be divided.
