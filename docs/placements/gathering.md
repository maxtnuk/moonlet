# Values that the compiler gathers

The files are in [`crates/compiler/compile/examples`](../../crates/compiler/compile/examples):

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
```

`softmax` needs all of the axis that it goes along. If it is divided, [the compiler](../../crates/compiler/compile/examples/scores/scores.place.moonlet) gathers it and says so on standard error, with the bytes:

```console
$ moonlet compile scores -o scores.system.moonlet
scores: model scores, topology one-node, placement scores
scores/scores.logical.moonlet:4:10: note: scores: 'norm = softmax over hidden (x)' cannot read the pieces of x, so hidden is gathered over chip. Each chip receives 96 bytes and holds 192
  | return softmax(x, over=hidden)
  |        ^
  help: to write it in the placement: x → whole
  in norm, called in line 7: return x + norm(x)
```

```console
$ moonlet show scores.system.moonlet --html gathered.html
gathered.html: open it in a browser
```

<!-- page: gathered.html at step 1 -->

- **step 1**: `nvswitch:ag1` gathers `x`. Each chip keeps its own piece of it too.
- **step 3**: `chip:e2` adds, and reads only a piece of `norm`, because the other operand `x` is divided.

`moonlet show` writes the same as `gives 96, holds 192`: what a chip has before and after the line.

The rule is: gather one operand if that is enough, and as little as makes the instruction possible, counted in the bytes that a device then has of it. Time is not estimated. So

- an axis that has to be whole is gathered, and the others stay divided. This also holds for an axis that `cut` or `join` goes along;
- of two operands that do not fit each other, the smaller one is gathered, and the right one if they have the same size. In attention that is divided by tokens, these are `k` and `v`, while `q` and the scores stay divided;
- an axis with only an upper bound counts with that;
- an operand is also gathered if the other one would need more padding than a plan can add. `flatten` can make such an axis: 6 heads of 3 cells over 4 chips are 24 cells with padding, and 18 cells are padded to 20.

A value is gathered once for all steps that read it in this way, and without its padding. It is not divided again, but a step whose other operand is divided reads only that piece. If this moves more than you want, divide another axis, or [say what becomes of the value](again.md).

The compiler stops instead

- if an axis is taken apart or put together (`unflatten`, `flatten`) and a device would not have one run of the cells, because dividing the right one of these axes needs no communication;
- if the layers of a `repeat` do not give back values that are divided like those they get.
