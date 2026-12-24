# A mixture of experts

Every token goes through two of eight experts, and each of two chips has four of them. The model can be written in two ways that give the same values:

```console
$ sed -n '/^# every expert/,/^  return experts/p' examples/moe/moe.logical.moonlet
# every expert computes every token
all(x : {tok, hidden}, p : Moe):
  return (wide(x, p.experts) * shares(x, p.router)) *[expert, ffn] p.experts.down

# an instruction of its own leaves out the experts with the share 0
chosen(x : {tok, hidden}, p : Moe):
  e = p.experts
  return experts(shares(x, p.router), x, e.gate, e.up, e.down, over=expert, hid=hidden, wide=ffn)
```

- `all` computes every expert for every token, and multiplies by the shares, most of which are 0.
- `chosen` uses an instruction of its own, `experts`, which leaves out those with the share 0.

The placement is the same line, `chip: expert`, and so is the communication:

```console
$ moonlet compile examples/moe --place all -o all.system.moonlet
examples/moe: model moe, topology two-chips, placement all
$ moonlet compile examples/moe --place chosen -o chosen.system.moonlet
examples/moe: model moe, topology two-chips, placement chosen
$ for p in all chosen; do moonlet show $p.system.moonlet | grep all_; done
ar1      all_reduce all  tok:6 hidden:8, 192  among 0 1
ar1      all_reduce chosen  tok:6 hidden:8, 192  among 0 1
```

```console
$ moonlet show all.system.moonlet --html moe.html
moe.html: open it in a browser
```

<!-- page: moe.html at step 8 -->

- **step 4**: `chip:e2` ends `wide`, for all 6 tokens and the 4 experts of the chip.
- **step 8**: `chip:e5` multiplies it by the `shares`. Most of them are 0, and that work was for nothing.
- **step 10**: `nvswitch:ar1` adds what the experts of the two chips gave.

What differs is the work. `all` computes 6 × 4 = 24 pairs of a token and an expert on each chip. This is what `chosen` computes:

```console
$ cargo build -q --manifest-path examples/moe/Cargo.toml --target-dir moe-target
$ moonlet split chosen.system.moonlet -o parts
parts: devices.txt p0.prog system.moonlet
$ SHOW_WORK=1 moonlet run parts --inputs examples/moe/inputs --results out --device-program chip=moe-target/debug/moe 2>&1 | grep ^experts | sort
experts 0 to 3: 5 of 24 pairs of a token and an expert computed
experts 4 to 7: 7 of 24 pairs of a token and an expert computed
```

How the 12 pairs fall on the chips depends on the tokens.

**The price of `chosen`:** its formula is now in Rust and not in the model, so `moonlet same` and `moonlet follow` cannot look inside.

The [README of the example](../../examples/moe/README.md) has a third way, in which the weights travel instead of the results, and the definition of `experts`.
