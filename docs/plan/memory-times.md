# What is slow with several memories

> **Provisional:** values in several memories [may change or go away](../../SPEC-PROVISIONAL.md#5-memory).

With the speeds of the devices, the page of a plan with [several memories](memory.md) has [times](times.md). Each memory has a row on the same time as the bars, so it shows what fills it, when, and what everything waits for. These speeds are made up:

```python
speeds = Hardware(1e14, 2e12, latency={"noc": 1e-6}, memories={"scratch": 2e13})
Plan.of(Path("examples/matmul-4-cores.system.moonlet")).show("slow.html", hardware=speeds)
```

`Hardware` is from `moonlet.cost`, and `Plan` from `moonlet.model`.

<!-- run:
python -c '
from pathlib import Path
from moonlet.cost import Hardware
from moonlet.model import Plan
speeds = Hardware(1e14, 2e12, latency={"noc": 1e-6}, memories={"scratch": 2e13})
Plan.of(Path("examples/matmul-4-cores.system.moonlet")).show("slow.html", hardware=speeds)'
-->

<!-- page: slow.html at 5 µs -->

- **5 µs**: `core:cp2` copies `W`, which takes 8.2 µs. The pale bars are copies.
- **9.24 µs**: `core:m1`, the product, takes 0.04 µs. The three copies around it take 13.3 µs.

## How the times are counted

- **A copy** takes its bytes ÷ the `bw=` between the two memories in the topology, here 32 GB/s. Without a `bw=` there are no times, and the error says where to write it. A `pad` or `trim` into another memory is timed the same way, or by its `bytes_per_s.pad` or `bytes_per_s.trim` if that takes longer.
- **Every other line** takes as long as the slowest memory that it reads or writes, or its multiplications if they take longer. Each memory but the default one needs a speed of its own: `memories=` in Python, and `memory_bytes_per_s.scratch` in a [file with constants](../cost.md#the-constants).
- **A device copies or computes,** one at a time, as with [`moonlet run --overlap`](../commands/run.md). Only communication is beside both.
- **A memory that several devices share is not slower for that.** Here four cores copy out of one `dram` at the same time, and each copy counts as if it were alone. If the `dram` cannot do that, the copies take longer than the page says.

If lines overlap, a memory can need more than `check --memory` says, as in [a run that overlaps them](memory.md#lines-that-overlap). If it is more than the memory has, the page says so.
