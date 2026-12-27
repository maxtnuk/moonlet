# The text of a topology

`print(chips.text)` for the two chips of [Getting started](../getting-started.md):

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
python files.py && cd mlp
cat two-chips.topo.moonlet
-->
```console
level chip device
level node = chip × 2  nvswitch
```

- **The first line** names what computes, here `chip`.
- **Each line after it** is a *level*: a group of what the line before it made, and the link that joins them. In Python, this is `.group("node", 2, "nvswitch")`.
- **The name of the link** is needed, also for a group of one: `level node = chip × 1  nvswitch`.
- **`bw=900`** after the link is its speed in GB/s, in each direction. It can be left out.

You can type `x` for `×`, and `#` starts a comment.

Four cores on two boards, as in [Divide over several levels](../placements/levels.md):

<!-- run:
cp ../crates/frontend/python/examples/small_mlp.py ../crates/frontend/python/examples/four_cores.py .
python -c "
from four_cores import cores
print(cores.text, end='')"
-->
```console
level core device
level board = core × 2  bus bw=100
level rack = board × 2  cable bw=10
```

`.edges` and `.add` write one or more lines each. `n` stands for every node, where Python has `...`:

<!-- run:
python -c "
from moonlet.topology import Topology
racks = Topology('chip').group('node', 4, 'pcie').group('rack', 2, 'ib')
racks = racks.add('nic', 'nic', count=2, per='node')
print(racks.edges([((..., c), ('nic', ..., c // 2)) for c in (0, 2)], 'link').text, end='')" | grep -E '^(element|edge)'
-->
```console
element nic[n, 0..1] nic
edge chip[n, 0] — nic[n, 0]  link
edge chip[n, 2] — nic[n, 1]  link
```

[Links and memories of a topology](../advanced/topologies.md) has the lines for memories. `Topology.of(Path("my.topo.moonlet"))` reads a file in Python.
