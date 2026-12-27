# Estimate the cost

**This command is built with Rust.** From Python you do not need it: [Find a fast placement in Python](cost/estimate.md).

How long would each instruction of a plan take on your hardware? `moonlet-cost` reads plans and computes **facts** about every instruction, such as its bytes and the links that it crosses. **A model turns the facts into times.** [Two models](../crates/compiler/cost/formulas.md) are here, and you can [write your own](../crates/compiler/cost/README.md#writing-a-model).

- **Every time is an estimate.** Compared with [two GPUs](benchmarks/estimates.md), with [one GPU](benchmarks/one-device.md) and with [one CPU](benchmarks/one-cpu.md).
- **Only single instructions are timed.** Totals add them up, so they are not the running time. What happens if [computing and communicating overlap](cost/overlap.md) is counted, not measured.
- **A loop over pieces** counts with all its rounds. The table has one row for each line in it, with the number of rounds: `chip:m1 ×8`.

## Two plans side by side

```bash
cargo install --locked --path crates/compiler/cost   # in the folder of the repository
cd crates/compiler/cost
moonlet-cost --constants example.constants tests/ir/ffn-node-chip.system.moonlet tests/ir/ffn-chip-node.system.moonlet
```

This prints one table for each file, and then compares them. The two files here have the same expression and topology (`node 2 × chip 2`, nvswitch 900 GB/s, ib 50 GB/s). Only the order of the digits that divide `ffn` differs. The end of the output:

| binary | kind | (1) count | (2) count | (1) basic estimate (s) | (2) basic estimate (s) | (1) ring estimate (s) | (2) ring estimate (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chip | load | 2 | 2 | — | — | — | — |
| chip | matmul | 1 | 1 | 8.000e-11 | 8.000e-11 | — | — |
| ib | all_gather | 1 | 1 | 5.005e-6 | 5.003e-6 | 5.120e-9 | 2.560e-9 |
| nvswitch | all_gather | 1 | 1 | 1.000e-6 | 1.000e-6 | 7.111e-11 | 1.422e-10 |
| total |  | 5 | 5 | 6.005e-6 (+ 2 without a time) | 6.003e-6 (+ 2 without a time) | 5.191e-9 (+ 3 without a time) | 2.702e-9 (+ 3 without a time) |

In (2) the pieces cross the slow `ib` first, while they are small. So by the formula of `ring`, which has no latency, its time on `ib` is half. At this tiny size latency is nearly everything, so the totals of `basic` are almost equal. `—` is an instruction without a time, and the lines under each table say why it has none.

The same two plans as [a page](plan/page.md), with the times of `basic`:

<!-- run: moonlet show crates/compiler/cost/tests/ir/ffn-node-chip.system.moonlet crates/compiler/cost/tests/ir/ffn-chip-node.system.moonlet --constants crates/compiler/cost/example.constants --html digits.html 2>&1 | diff - <(printf '%s\n' 'digits.html: open it in a browser') -->

<!-- page: digits.html at 5.5 µs -->

- **0.5 µs**: each chip gives a quarter of the result, in the first plan over `nvswitch:ag1`, and in the second one over `ib:ag1`.
- **5.5 µs**: now it gives a half, in the first plan over the slow `ib:ag2`, and in the second one over `nvswitch:ag2`.

## The constants

The file of `--constants` is for the model `basic`. It has a name and a number in each line, and `#` starts a comment:

```text
muls_per_s          1e14   # multiplications per second of one device
memory_bytes_per_s  2e12   # bytes per second that one device reads and writes in its own memory
latency.nvswitch    1e-6   # seconds, for each kind of link
latency.cable       5e-6
bytes_per_s.softmax 5e11   # optional: a speed for one instruction, instead of the first two
start               2e-6   # optional: seconds that every compute instruction takes besides
step.softmax        4e-7   # optional: seconds for each cell along the axis, if it is not the last one
```

- **The first two are needed.** An unknown name is an error.
- **`latency.<link>`** has the name that the link has in the topology, also one of your own such as `cable`. A communication that crosses a link without this line gets no time.
- **`memory_bytes_per_s.<memory>`** is needed for each [other memory](plan/memory-times.md) that a value of the plan is `in`.
- **`bytes_per_s.<instruction>`** is for any compute instruction, and for `load`, which has no time without it. The bytes are those read and written.
- **`start`** is added once to every compute instruction, in a loop in every round. Without the line it is 0. It is not added to `load`, or to communication, which has its latency. It matters for many small instructions: the shortest ones on one GPU [took 1.4 to 2.7 µs](benchmarks/one-device.md#one-gpu).
- **`step.<instruction>`** is for an instruction that is slower along another axis than the last one. On a GPU, PyTorch does `softmax` line by line there: 4096 × 4096 cells took 1.69 ms, not 0.08.
- **Bandwidths are not here.** They are in the topology, `bw=50`, in GB/s in one direction. 1 Gb/s Ethernet is `eth bw=0.125`.
- **The values in `example.constants` are only illustrative.** They were not measured and do not come from product tables. Replace them with those of your hardware: Python can [measure a GPU](cost/estimate.md#measure-a-gpu). [`rtx-4060-ti.constants`](../crates/compiler/cost/rtx-4060-ti.constants) has the speeds of one GPU, [measured](benchmarks/one-device.md#one-gpu).

Bytes follow from the element type that each value has in the file: a cell of `bf16`, as in the two files above, takes 2 bytes.

[Facts](../crates/compiler/cost/facts.md) are what is counted without any constants: `moonlet-cost --facts <file>`.
