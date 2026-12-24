# The text of a placement

```console
$ cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
$ python files.py && cd mlp
$ cat split-ffn.place.moonlet
place mlp on G:
  chip: ffn
```

- **`place mlp`** names the function of the model. `on G` is always the same, and stands for the topology.
- **`chip: ffn`** is `{"chip": "ffn"}` in Python: what stands before the colon is the key, and the rest the value. A line without a colon is cut after its arrow: `x → whole` is `{"x ->": "whole"}`.

[All lines of a placement](../placements/lines.md) has every line that you can write. `Placement(model, chips, Path("split-ffn.place.moonlet"))` reads a file in Python, and a `str` in its place is the text itself. The topology can be given like this too.

## Look at it

`moonlet show` says what the placement means for every input, before anything is compiled:

```console
$ moonlet show . --place split-ffn
.: model mlp, topology two-chips, placement split-ffn
levels: chip 2
divided: ffn:16/chip

mlp
  x : {tok:8, hidden:4} f32 ^
  up : {hidden:4, ffn:16/chip} f32
  down : {ffn:16/chip, hidden:4} f32
```

`ffn:16/chip` is an axis that is divided over the chips, and `^` means that all have the same.

## Several placements

If the folder has more than one topology or placement, say which. Their names are those of the files, without the ends:

```console
$ sed 's/ffn/hidden/' split-ffn.place.moonlet > split-hidden.place.moonlet
$ printf 'place mlp on G:\n  chip: fnn\n' > wrong.place.moonlet
$ moonlet compile . --place split-hidden
.: model mlp, topology two-chips, placement split-hidden
output/split-hidden.system.moonlet
```

Without that, `moonlet compile` lists what fits together:

```console
$ moonlet compile .
.: there are 3 placements

  model       mlp
  topology    two-chips
  placement   split-ffn      fits two-chips
              split-hidden   fits two-chips
              wrong          fits none of them

Choose, for example:
  moonlet compile . --place split-ffn
```

## Two axes over one level

`chip: head` and `chip: ffn` in two lines are for axes that never meet in one value. For two that do meet, `chip: (hidden:2 · ffn)` divides a level into two parts: 2 pieces of `hidden`, each for half of the chips, which divide `ffn`. The two parts must have different sizes, such as 2 × 4 for 8 chips. With 4 chips, write two [levels](topology.md).
