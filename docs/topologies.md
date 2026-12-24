# Describe the devices

A topology says which devices there are, and what joins them. These are the two chips of [Getting started](getting-started.md):

```python
chips = Topology("chip", node=Level(2, "nvswitch"))
```

- **`"chip"`** names what computes.
- **`node=Level(2, "nvswitch")`** is a *level*: each `node` is a group of 2 chips, and `nvswitch` is the link that joins them.
- **`bw=900`** can be added to a `Level`. It is the speed of the link in GB/s, in each direction, and only needed to [estimate times](python/estimate.md).

One device is a group of one: `Topology("chip", node=Level(1, "nvswitch"))`.

## Several levels

The names are yours. Moonlet knows no kind of device or link, so another machine has other names, and as many levels as you want. They go from the inside out. These are four cores on two boards, and the link between the boards is slow:

```python
cores = Topology(
    "core",
    board=Level(2, "bus", bw=100),
    rack=Level(2, "cable", bw=10),
)
```

The name of a level is that of the group, and in a placement it stands for its groups: `"board"` divides something over the two boards, and `"core"` over the two cores of each. The outermost, `"rack"`, is there only once, so nothing can be divided over it.

The devices need not exist. To run a plan, Moonlet starts a process on this computer for each of them, and a plan can be made and looked at for any number.

## Next

[Write a placement](placements.md), which divides the model over these devices.

Members that are joined in a ring, without a switch, are a `Level` with `shape="ring"`. Single links and devices with several memories have to be [written as a text](advanced/topologies.md).
