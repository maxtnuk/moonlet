# Switches and network cards

`.add` adds what links go through, such as a switch or a network card. A group has its switch already, so this is only for one that joins some of its chips. Here, the chips 0 and 1 are on one switch, and 2 and 3 on another:

```python
switches = four.add("sw", "switch", count=2).edges([(c, ("sw", c // 2)) for c in range(4)], "nvlink", bw=900)
```

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/pairs.py .
python pairs.py | grep '^switches:'
-->
```console
switches: nvlink:ar1 0.14 ns
switches: pcie:ar2 2.00 ns
```

These are the steps and times of the [pairs](topologies.md#faster-links-between-some-devices), which are joined without a switch.

The first word is a name of yours, and the second the kind. In an edge, the name comes first:

| Added | In an edge |
|---|---|
| `.add("sw", "switch")` | `"sw"`, there is only one |
| `.add("sw", "switch", count=2)` | `("sw", 0)` and `("sw", 1)` |
| `.add("nic", "nic", per="node")`, one in each node | `("nic", 1)` is that of node 1, `("nic", ...)` that of every node |
| `.add("nic", "nic", count=2, per="node")` | `("nic", 1, 0)` is the first of node 1, `("nic", ..., 0)` the first of every node |

The kind `"device"` says that it computes, as a CPU does.

The compiler computes nothing on them, but it uses links that go through one: chips that share an `nvlink` switch add their parts first, and send to each other over it, as with an edge between them.

Try it: `python crates/frontend/python/examples/pairs.py`, [the whole file](../../crates/frontend/python/examples/pairs.py)
