# all_to_all: divide along another axis

Each device has some of the rows, and next needs some of the columns, for all rows. So it cuts its rows into one part for each device, and gives each its part. In this plan the first `softmax` needs all of `h`, and the second one all of `tok`:

```console
$ cat crates/compiler/compile/examples/again/again.place.moonlet
place f on G:
  chip: tok
  a → chip: h
$ moonlet compile crates/compiler/compile/examples/again -o all-to-all.system.moonlet
crates/compiler/compile/examples/again: model again, topology one-node, placement again
$ moonlet show all-to-all.system.moonlet --html all-to-all.html --from crates/compiler/compile/examples/again
crates/compiler/compile/examples/again: model again, topology one-node, placement again
all-to-all.html: open it in a browser
```

<!-- page: all-to-all.html at step 2 -->

- **step 1**: `chip:e1` makes `a`, on each chip for half of the tokens, `tok:8/chip`.
- **step 2**: `nvswitch:aa1` gives each chip half of the columns, `h:4/chip`, for all tokens. A chip receives 32 bytes.
- **step 3**: `chip:e2` goes along `tok`, of which it has all now.

With an [`all_gather`](all-gather.md), a chip would receive 64 bytes here, and then use only half of what it has. The more devices, the more it saves: of a value of S bytes on k devices, each receives S·(k−1)/k² bytes, and with an `all_gather` S·(k−1)/k.

The reason is the line `a → chip: h`. The compiler writes an `all_gather` for it if something reads all of `a`, if the model returns `a`, or if pieces of the same axis have to come together over several levels. Then a warning at the line says why, and how many bytes a device receives. Without such a line it [gathers](../../placements/gathering.md), and says which line would send less, if it knows one.
