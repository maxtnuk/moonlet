# Does computing hide the communication?

A device that computes while it communicates loses no time on the communication. `moonlet-cost` says how much of it is hidden like this, for a model that has a time for every instruction. This plan computes two halves of a batch, each through two layers:

```bash
cd crates/compiler/cost
moonlet-cost --constants example.constants --loaded tests/ir/two-batches.system.moonlet | grep -A 9 '^- basic'
```

```text
- basic: 5.377e-3 s with one line after the other, 4.855e-3 s if computing and communicating overlap: 25 % of the communication is hidden behind computing
  - nvswitch:ar1: 5.230e-4 s not hidden: chip:m3, which is computed next, waits for it; chip:e6 could be computed meanwhile, but is a later line
  - nvswitch:ar3: 5.230e-4 s not hidden: chip:m7, which is computed next, waits for it
  - nvswitch:ar4: 5.230e-4 s not hidden: chip:e9, which is computed next, waits for it
```

The same in a browser:

```console
$ moonlet show crates/compiler/cost/tests/ir/two-batches.system.moonlet --html two-batches.html --constants crates/compiler/cost/example.constants
two-batches.html: open it in a browser
```

<!-- page: two-batches.html -->

- **1.2 ms**: not hidden. `nvswitch:ar1` is on its way, and the chips wait for it.
- **2.4 ms**: hidden. `nvswitch:ar2` is on its way, and meanwhile the chips compute the other half of the batch, `chip:m5`.

The words:

- **One line after the other** is what the devices of `moonlet run` do. The time ends when the last device is done.
- **Overlap** is the same plan on devices that compute and communicate at the same time, as those of [`moonlet run --overlap`](../commands/run.md#details) do, with the same lanes.
- **Hidden** is the part of the time of communication in which the same device computes too.
- **`--loaded`** gives `load` no time, as in every run but the first if the weights stay on the devices. Without it, the constants need `bytes_per_s.load`.

In Python, these numbers are `overlapped`, `hidden` and `exposed` of [an estimate](../python/estimate.md), and `spans` has when each line runs. In Rust, that is `moonlet_cost::Times`.

## How it is counted

Every device has a lane for computing and one for each kind of link. A line starts when its lane is free and all lines in its `after` are done. A `copy` to [another memory](../plan/memory-times.md) is in the lane for computing. The devices of a group start a communication together. If layers are on different nodes, each device has only its own lines.

Lanes take their lines in the order of the file. So a line that has to wait stops those behind it, and the output names one that could be computed meanwhile. Another order of the lines in the model can hide more. No order is searched for.

**A loop over pieces** has what computes and its links for itself, as in `moonlet run --overlap`. Its rounds are done one after the other, line by line, so nothing in it is hidden. With [`ahead`](../placements/loops.md#rounds-that-overlap) they overlap, and this says how much that hides. Two MLP layers on 8 chips (8192 tokens, hidden 4096, ffn 16384), with the constants above:

| 8 pieces of `tok` | time | hidden |
|---|---|---|
| written out | 3.28 ms | 94 % |
| a loop | 4.99 ms | 0 % |
| a loop with `ahead=1` | 3.80 ms | 56 % |
| a loop with `ahead=2` | 3.01 ms | 94 % |

## What is not in it

- **Putting together the results of the rounds** takes no time here. Written out, `cut` and `join` do.
- **The devices are never late.** The times of the single lines are [estimates](../benchmarks/one-device.md), and the overlap is counted from them. One plan of 8 parts, in two orders, was run on 4 devices with messages that took a fixed time, and counted from the measured times of its lines. If computing took a fixed time too, 41 % and 93 % was hidden, and 44 % and 94 % counted. If the CPU computed, only 25 % and 64 %, and 44 % and 93 % counted: devices that share a computer drift apart, and wait for the slowest.
- **Computing and communicating slow each other down** if they use the same memory. Here they do not, and neither do devices that share a memory.
- **A communication that crosses two kinds of links** is only in the lane of its own kind.
