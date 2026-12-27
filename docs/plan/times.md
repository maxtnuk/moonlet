# Show times in the picture of a plan

[The page of a plan](page.md) only has the order of the lines, until you give it times. They come from an estimate or from a run, and `Times` on the page chooses:

| Times | A bar is as long as |
|---|---|
| what could run together | every other one. A line is in the first step in which all that it waits for is over |
| order only | every other one. A device does one line at a time |
| estimate | multiplications ÷ speed, or bytes ÷ speed of the memory, if that is longer. For communication, latency + bytes ÷ bandwidth. For a [copy to another memory](memory-times.md), bytes ÷ bandwidth |
| measured | the line took in a run |

An address that ends in `#at=3.2 µs` opens the page at that moment.

## What could run together

Without times, a page opens with this. In [an attention](../examples/attention.md#the-placement), the products for `q`, `k` and `v` read the same `x` and do not wait for each other. So all three are in step 1, one above the other.

**It says what could run together, and not what does.** When the plan runs, a device and a link still do one after the other, as in *order only*.

- Of more than four lines in a step, three are drawn, and `+ 2 more` opens the others.
- The rounds of a [loop](../placements/loops.md) without `ahead` wait for each other, and so do the lines in it.
- *order only* comes first if no two lines could run together, and in a plan with [several memories](memory.md), where more would be in them than the plan ever has.

`#at=step 3` is a step of what the page opens with, and `#at=step 3&times=order` one of *order only*.

## Estimated times

They need the speeds of your devices: `plan.show("plan.html", hardware=gpu)`. [An example](../cost/estimate.md#the-times-on-a-page) shows such a page, and [`Hardware.measure`](../cost/estimate.md#measure-a-gpu) finds the speeds of a GPU.

The estimate is that of [`moonlet-cost`](../cost/overlap.md), with and without overlap, and [this far off](../benchmarks/one-device.md).

## Measured times

They need a run, and the command `moonlet`. `plan.save("plan.system.moonlet")` and `gpu.save("my.constants")` write the files for it:

```bash
moonlet run plan.system.moonlet --times --random 1 --json > plan.times
moonlet show plan.system.moonlet --html plan.html --constants my.constants --times plan.times
```

The measured times are one run, and [those of this computer](../running/times.md): its CPU and its loopback network.

Both kinds can stand one above the other, and so can [several placements](compare.md), but only with estimates.

Not every plan can have both kinds: [the limits](../limits/page.md#times-of-a-plan).
