# Divide over several levels

Chips are in a node, nodes in a rack, racks in a cluster. You can have as many levels as your machine has, with any names. A line more in the topology and a line more in the placement divide the same model once more:

![The same model on 2, 4 and 8 chips. "chip: ffn" cuts the columns of wide for the two chips of a node. "node: batch" also cuts its rows, for the two nodes of a rack. "rack: layer" gives each of the two racks one layer.](../images/levels-grow.svg)

The axis `tok` is not divided and not drawn. The model has two layers, and says nothing about devices:

```console
$ cp -r examples/levels my-levels && cd my-levels
$ cat net.logical.moonlet
mlp(x : {batch:4, tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):
  wide = silu(x *[hidden] up)
  return x + (wide *[ffn] down)

net(x : {batch, tok, hidden}, up : {layer:2, hidden, ffn}, down : {layer, ffn, hidden}):
  return repeat mlp over layer (x, up, down)
$ cat eight-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
level rack = node × 2  ib bw=50
level cluster = rack × 2  ethernet bw=12.5
$ cat eight-chips.place.moonlet
place net on G:
  rack: layer
  node: batch
  chip: ffn
```

`pod`, `board` or `socket` would do as well: the placement only has to use the names of the topology.

## What the chips send

<!-- page: eight-chips.html -->
![Rack 0 computes layer 0. In each node, nvswitch adds the two parts of a sum. Then each chip sends its piece over ethernet to the chip in the same place of rack 1, which computes layer 1 in the same way. At the end, ib joins the two halves of batch.](../images/levels-flow.svg)

Each level has its own link, and what crosses it follows from the axis on that level:

```console
$ for n in two four eight; do
>   moonlet compile . --topo $n-chips --place $n-chips 2>/dev/null
>   echo "$n chips:" $(moonlet show output/$n-chips.system.moonlet | grep ^held | cut -d, -f1)
> done
output/two-chips.system.moonlet
two chips: held 2944
output/four-chips.system.moonlet
four chips: held 1664
output/eight-chips.system.moonlet
eight chips: held 1408
$ grep -oE '^  (nvswitch|ib|ethernet).* → [^ ]*' output/eight-chips.system.moonlet
  nvswitch:ar1@0: all_reduce dot@0.p group=chip op=sum order=[0 1] → dot@0
  ethernet:sd1@0: send mlp@0 group=rack from=0 to=1 → mlp@0.to1
  nvswitch:ar1@1: all_reduce dot@1.p group=chip op=sum order=[0 1] → dot@1
  ib:ag1: all_gather mlp@1 group=node axis=batch order=[0 1] → net
```

`held` is what one chip has at most at once, in bytes. [`moonlet show`](../plan/devices.md) has the rest, and [draws it for a browser](../plan/page.md):

```console
$ moonlet show output/eight-chips.system.moonlet --html eight-chips.html
eight-chips.html: open it in a browser
```

- **step 4**: `nvswitch:ar1@0` adds inside each node of rack 0. Rack 1 waits.
- **step 6**: `ethernet:sd1@0` crosses the outermost level, from rack to rack.
- **step 10**: `nvswitch:ar1@1`, the same sum as in step 4, now in rack 1.
- **step 12**: `ib:ag1` joins the two halves, `axis=batch`, between the nodes of rack 1.

Another placement on the same chips needs no other model. Here all eight chips do the same, and nothing is sent between the layers:

```console
$ sed 's/rack: layer/rack: batch/; s/node: batch/node: tok/' eight-chips.place.moonlet > same-work.place.moonlet
$ cat same-work.place.moonlet
place net on G:
  rack: batch
  node: tok
  chip: ffn
$ moonlet compile . --topo eight-chips --place same-work -o - | grep -oE '^  (nvswitch|ib|ethernet).* → [^ ]*'
.: model net, topology eight-chips, placement same-work
  nvswitch:ar1@0: all_reduce dot@0.p group=chip op=sum order=[0 1] → dot@0
  nvswitch:ar1@1: all_reduce dot@1.p group=chip op=sum order=[0 1] → dot@1
  ib:ag1: all_gather mlp@1 group=node axis=tok order=[0 1] → net.g1
  ethernet:ag2: all_gather net.g1 group=rack axis=batch order=[0 1] → net
```

## One axis over two levels

`node,chip: ffn` gives each chip of a rack a quarter of `ffn`: `ffn:16/(node·chip)`. The sum over it is then added up in two steps, `+node +chip`.

In which order something is added up or gathered, and in which stages, comes from the topology, and `--stop-after divide` gives the reason for each.

- **Sums go from the inside out**: over the chips of a node first, on the fast links, then over the nodes.
- **Stages.** If `edge` lines join some devices of a level with faster links, these make their sums first, and the slower links add up the results. With `nvlink` between the chips 0 and 1 and between 2 and 3, a sum over 4 chips is `group=chip[{0 1}{2 3}]` on `nvlink`, and then `group=chip[{0 2}{1 3}]`. This needs a `bw` on the links. The IR has stages only for all devices of a level, so a sum over a part of it is one step over the link of the level.
- **An axis over several levels** is gathered with the digit that counts least first, so that each step joins neighbouring pieces. If there is a choice between axes, the inner level comes first.
- If the faster links join parts of different sizes, or not in the same way in every node, the compiler stops.
