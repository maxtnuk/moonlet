# Describe the devices

A topology says which devices there are, and what joins them. These are the two chips of [Getting started](getting-started.md):

```python
chips = Topology("chip").group("node", 2, "nvswitch")
```

- **`"chip"`** names what computes.
- **`.group("node", 2, "nvswitch")`** makes a *level*: 2 chips are one `node`, and `nvswitch` is the link that joins them.
- **`bw=900`** can be added to a group. It is the speed of the link in GB/s, in each direction, and only needed to [estimate times](python/estimate.md).

One device is a group of one: `Topology("chip").group("node", 1, "nvswitch")`.

## Several levels

The names are yours. Moonlet knows no kind of device or link, so another machine has other names, and as many levels as you want. **You write them in the order in which you put the machine together**, from the inside out: each `.group` takes what the one before it made. These are four cores on two boards, and the link between the boards is slow:

```python
cores = (
    Topology("core")
    .group("board", 2, "bus", bw=100)  # two cores make a board
    .group("rack", 2, "cable", bw=10)  # two boards make a rack
)
```

The name of a level is that of the group, and in a placement it stands for its groups: `"board"` divides something over the two boards, and `"core"` over the two cores of each. The outermost, `"rack"`, is there only once, so nothing can be divided over it.

The devices need not exist. To run a plan, Moonlet starts a process on this computer for each of them, and a plan can be made and looked at for any number.

## Next

[Write a placement](placements.md), which divides the model over these devices.

Members that are joined in a ring, without a switch, are a group with `shape="ring"`. A faster link between two of the chips, and devices with several memories, are under [Links and memories of a topology](advanced/topologies.md).
