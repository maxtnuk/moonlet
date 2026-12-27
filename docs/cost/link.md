# Measure a link

An estimate needs to know how fast the devices communicate. This program measures it, in two seconds on two GPUs:

```python
from moonlet.cost import Link

print(Link.measure())
```

```bash
torchrun --nproc-per-node 2 link.py
```

Each process prints the same line:

```text
Link(bw=26.8, latency=2.6e-05)
```

`bw` goes into the topology, and `latency` into the hardware:

```python
chips = Topology("chip").group("node", 2, "pcie", bw=26.8)
gpu = replace(Hardware.of("my.constants"), latency={"pcie": 2.6e-5})
plan = Placement(model, chips, {"chip": "ffn"}).compile()
print(estimate(plan, gpu, loaded=True))
```

Take measured numbers: the data sheet of this link says 63 GB/s, and nothing about a latency.

- **For each level,** name one device of each part. With two nodes of two chips each, `Link.measure([0, 1])` is the link in a node, and `Link.measure([0, 2])` the one between nodes. All processes call both, and all get the same answers.
- **It uses NCCL,** or Gloo without a GPU. If your program has a process group already, it uses that one. Call `torch.cuda.set_device` before.

## What the numbers are

`all_reduce` and `all_gather` run 16 times in a row, as in the layers of a model, with few and with many bytes. With `bw` and `latency`, [the formula](../../crates/compiler/cost/formulas.md) gives the mean of their times.

Two numbers cannot fit everything. Between two GPUs over PCIe gen5:

| | measured | by the formula |
|---|---|---|
| `all_reduce`, `all_gather`, 1 MiB to 64 MiB | 62 µs to 2.65 ms | −6 % to +7 % |
| the same, up to 64 KiB | 9 to 15 µs | 27 to 29 µs |
| `all_to_all`, 64 MiB on the link | 3.59 ms | 2.53 ms |

So a plan with many small communications looks too slow, and one with a large `all_to_all` too fast.
