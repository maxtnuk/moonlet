# Devices with several memories

> **Provisional:** values in several memories [may change or go away](../../SPEC-PROVISIONAL.md#5-memory).

A topology can say which memories a device has. A value is then in one of them: `in scratch` at the end of its type, or nothing for the default memory. In [`matmul-4-cores.system.moonlet`](../../examples/matmul-4-cores.system.moonlet), four cores share a `dram`, each has a small `scratch`, and they multiply only what is there:

```text
  memory dram of chip  dram size=16GiB
  memory scratch of core  scratchpad size=512KiB  from dram bw=32
  compute matmul, mul, add in scratch
```

So `copy` lines bring the values there and back. With `--memory`, `moonlet check` also says how much of each memory is used, in which line most of it, and by what. For this plan:

<!-- run: moonlet check --memory examples/matmul-4-cores.system.moonlet | sed '$d' -->
```console
examples/matmul-4-cores.system.moonlet: 7 instructions, 0 violations, 0 notes
  memory dram: 1179648 of 17179869184 bytes at core:ld2 (line 10): W 4 × 262144, x 4 × 32768
  memory scratch: 425984 of 524288 bytes at core:m1 (line 13): W.s 262144, product.s 131072, x.s 32768
```

If it is more than the memory has, that is a violation (ME4). [SPEC-PROVISIONAL 5](../../SPEC-PROVISIONAL.md#5-memory) says what is counted. The CPU can run such a file, but only [imitates the memories](../running/memories.md).

All values together can fit although one device has more than its part, which is the size divided by the number of devices that share the memory. That is no violation, but `--memory` notes it, because a device that [keeps to its part](../extending/device.md) can stop there:

```text,wrap
note ME4  core:cp3 (line 14): this line needs 2080 bytes of `dram` on device 1 (`chip:0 core:1`), but each of the 4 devices that share it has a part of 2 KiB: `x` 1040 bytes, `y` 1040 bytes; all values together fit
```

## What is where

[The page of a plan](page.md) draws each memory by itself. `Plan.of(Path("matmul-4-cores.system.moonlet")).show("memories.html")`, with `Plan` from `moonlet.model`, reads the file and draws it:

<!-- run:
python -c '
from pathlib import Path
from moonlet.model import Plan
Plan.of(Path("examples/matmul-4-cores.system.moonlet")).show("memories.html")'
-->

<!-- page: memories.html at step 3 -->

- **dram** stands once above the cores, because they share it. Each **scratch** is in the card of its core.
- **step 3**: `core:cp1` copies `x` to every scratch. A solid line with a box is a copy from one memory to another. A dotted line is communication.
- **step 5**: `core:m1` reads and makes only what is in the scratch, and this is when most is there: 416 of 512 KiB. The red mark is that most. The small picture below and the row under the bars have every step.
- **step 7**: `noc:ar1` adds the four parts, in the dram.

The bytes are those of `check --memory`. The small picture says how much is there, and not at which address. With speeds, the page also shows [when it is there, and what is slow](memory-times.md).

## Lines that overlap

ME4 is about lines that are done one after the other. With [`moonlet run --overlap`](../commands/run.md), values stay longer: what a slow message reads is still there while the lines after it are computed. So every device counts once more before it starts, and stops if it needs more than its part of a memory:

```text
to compute while it communicates, this device needs 10 KiB of `ram` at `chip:h2`, and it has 9 KiB: `y` 4 KiB, `x` 2 KiB, `z` 2 KiB, `w` 2 KiB. Run the lines one after the other
```

- **However long a message takes,** there is never more than this, and there can be as much. In a loop with [`ahead`](../placements/loops.md#rounds-that-overlap) it can be more than any run needs, and also if the queues have more than a million moments together. Then a plan that would fit can be refused.
- **Its part,** and not the whole of a shared memory, because devices that overlap their lines do not wait for each other.
- Only values are counted, as in ME4.
