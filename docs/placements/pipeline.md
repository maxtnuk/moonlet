# Put layers on different nodes

Two layers on two nodes:

```python
class Scale[h](Params):
    w: {h}


class Net[h, layer](Params):
    layers: Stack[layer, Scale[h]]


def step[tok, h](x: {tok, h}, p: Scale[h]) -> {tok, h}:
    return silu(x * p.w)


def net[tok, h, layer](x: {tok, h}, p: Net[h, layer]) -> {tok, h}:
    for q in p.layers:
        x = step(x, q)
    return x


model = Model(net, {"tok": 8, "h": 4, "layer": 2})
chips = Topology("chip").group("node", 2, "nvswitch").group("rack", 2, "ib")
```

`Stack` has [the weights of each layer](../models/layers.md), and is from `moonlet.weights`, as `Params` is. `{"node": "layer"}` gives each node its layers:

```python
if __name__ == "__main__":
    plan = Placement(model, chips, {"node": "layer"}).compile()
    plan.show("pipeline.html")
    print(plan.text, end="")
```

The last part of the text of the plan, from `program` on:

<!-- run:
cp crates/frontend/python/examples/pipeline.py .
python pipeline.py | sed -n '/^program/,$p'
-->
```console
program
  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^chip @node:0
  chip:ld1@0: load p_layers_w@0 ← ext → p_layers_w@0 : {h:4} f32 ^chip @node:0
  chip:ld1@1: load p_layers_w@1 ← ext → p_layers_w@1 : {h:4} f32 ^chip @node:1
  chip:e1@0: mul x[tok, h], p_layers_w@0[h] → mul@0 : {tok:8, h:4} f32 ^chip @node:0  after(chip:ld1, chip:ld1@0)
  chip:e2@0: silu mul@0[tok, h] → step@0 : {tok:8, h:4} f32 ^chip @node:0  after(chip:e1@0)
  ib:sd1@0: send step@0 group=node from=0 to=1 → step@0.to1 : {tok:8, h:4} f32 ^chip @node:1  after(chip:e2@0)
  chip:e1@1: mul step@0.to1[tok, h], p_layers_w@1[h] → mul@1 : {tok:8, h:4} f32 ^chip @node:1  after(ib:sd1@0, chip:ld1@1)
  chip:e2@1: silu mul@1[tok, h] → net : {tok:8, h:4} f32 ^chip @node:1  after(chip:e1@1)
  return net
```

<!-- page: pipeline.html at step 3 -->
![Node 0 reads row 0 of w and computes layer 0. ib sends the result to node 1, which reads row 1 of w, computes layer 1, and has the answer.](../images/pipeline.svg)

- **step 2**: `chip:e2@0` ends layer 0 on node 0. Node 1 has nothing to compute yet.
- **step 3**: `ib:sd1@0` sends the result, from each chip to the one in the same place of node 1.
- **step 4**: `chip:e1@1` begins layer 1. Node 0 has nothing left to do.

`load p_layers_w@1` stands only on node 1: each node holds only the weights of its own layers. The picture calls them `w@0` and `w@1`. To run it, [give each layer its weights](../models/layer-weights.md).

Each node gets a block of layers. What a layer computes, and the weights that only it reads, are then only on the devices of its node: `@node:0` in the type. The rest follows from who reads what:

- What is computed from the result of a layer is where that layer is. So the last node returns the value.
- What comes before the layers is where it is read. If several nodes read it, all devices load or compute it: a table that the first and the last step use, or a value that every layer needs. If the layers need all of such a value and each chip has a piece, it is gathered once, before the layers.
- If a layer reads something that is only on another node, that node sends it: `send`, over the link of the outermost level in which the two differ, or over [faster links](../advanced/topologies.md) that join the two. Each device sends its piece to the device with the same place in the other node.
- **Write the layers as a loop over the `Stack`.** If your function calls them one by one, with `p.layers[0]` and `p.layers[1]`, every node computes all of them, and a warning says so.

`moonlet compile --stop-after locate` says for every value where it is and why, and what is sent. The compiler stops

- if a step outside of the layers needs results of two nodes, because the placement does not say which of them computes it;
- if something reads the weights of all layers at once;
- if the axes of two repeats are to be divided.

## Divide inside of each node too

Add an entry, here for `h`: `{"node": "layer", "chip": "h"}`. The chips of a node then share each of its layers, and each sends only its piece to the next node. `print(plan)` says:

<!-- run: python -c 'from pipeline import *; print(Placement(model, chips, {"node": "layer", "chip": "h"}).compile())' -->
```console
4 chips: 2 nodes of 2, not all do the same
chips 0 1 (node 0)
  each has   x: tok 8, h 2 of 4, f32
             p.layers.w, layer 0 of 2: h 2 of 4, f32
  computes   mul, silu
  sends      step over ib, 64 bytes
chips 2 3 (node 1)
  each has   p.layers.w, layer 1 of 2: h 2 of 4, f32
  receives   step over ib, 64 bytes
  computes   mul, silu
  sends      all_gather of net over nvswitch, 128 bytes
```

Try it: `python crates/frontend/python/examples/pipeline.py`, [the whole file](../../crates/frontend/python/examples/pipeline.py)
