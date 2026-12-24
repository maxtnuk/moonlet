# Divide a value again in the middle

A line with a value to the left of the arrow says how it is divided after it is made. It comes before the [rules](communication.md) that say what a device has of it. Here `softmax` over `h` and then over `tok` can both be divided:

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ cat again/again.logical.moonlet
f(x : {tok:8, h:4}, w : {h, o:4}):
  a = softmax(x, over=h)
  b = softmax(a, over=tok)
  return b *[h] w
$ cat again/again.place.moonlet
place f on G:
  chip: tok
  a → chip: h
$ moonlet compile again -o - | sed -n '/^program/,$p'
again: model again, topology one-node, placement again
program
  chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f32
  chip:ld2: load w ← ext → w : {h:4, o:4} f32 ^
  chip:e1: softmax x[tok/chip, h] over=h → a : {tok:8/chip, h:4} f32  after(chip:ld1)
  nvswitch:ag1: all_gather a group=chip axis=tok order=[0 1] → a.whole1 : {tok:8, h:4} f32 ^  after(chip:e1)
  chip:e2: softmax a.whole1[tok, h/chip] over=tok → b : {tok:8, h:4/chip} f32  after(nvswitch:ag1)
  chip:m1: matmul b[tok, h/chip], w[h/chip, o] contract=h → f.p : {tok:8, o:4} f32 +chip  after(chip:e2, chip:ld2)
  nvswitch:ar1: all_reduce f.p group=chip op=sum order=[0 1] → f : {tok:8, o:4} f32 ^  after(chip:m1)
  return f
```

```console
$ moonlet show again --html again.html
again: model again, topology one-node, placement again
again.html: open it in a browser
```

<!-- page: again.html at step 2 -->

- **step 1**: `chip:e1` makes `a`, on each chip for half of the tokens.
- **step 2**: `nvswitch:ag1` gathers all of `a`. That is more than a chip needs, but the compiler has nothing yet that sends each chip only its piece.
- **step 3**: `chip:e2` reads its piece, `h/chip`, for all tokens.

More about such a line:

- Everything that reads the value reads the changed one. If one of its readers cannot, it is [gathered](gathering.md) for that one.
- `whole` gathers over all levels. `a → chip: whole` and `a → chip: h` change only what the chips divide; what the nodes divide stays, and keeps its padding.
- If the pieces that stay are not next to each other, as with `node: whole` for an axis that `node,chip` divides, all of the axis is gathered first.
- **The name** is that in the logical file: an input, or the left side of a line. In a function that is called, the name of the function comes first, `attention.k`, and the line is about every call and every layer. A part of a line has no name, and a name that is used for several values does not say which, so give the value one in the model.
- The layers of a `repeat` still have to give back values that are divided like those they get.
- A line that changes nothing gets a warning.
