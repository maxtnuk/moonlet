# Show times in the picture of a plan

[The page of a plan](page.md) only has the order of the lines, until you give it times. They come from an estimate or from a run, and `Times` on the page chooses:

| Times | A bar is as long as |
|---|---|
| order only | every other one: nothing is known but the order |
| estimate | multiplications ÷ speed, or bytes ÷ speed of the memory, if that is longer. For communication, latency + bytes ÷ bandwidth. For a [copy to another memory](memory-times.md), bytes ÷ bandwidth |
| measured | the line took in a run |

An address that ends in `#at=3.2 µs` opens the page at that moment.

## Estimated times

They need the speeds of your devices: `plan.show("plan.html", hardware=gpu)`. [An example](../python/estimate.md#the-times-on-a-page) shows such a page, and [`Hardware.measure`](../python/estimate.md#measure-a-gpu) finds the speeds of a GPU.

The estimate is that of [`moonlet-cost`](../cost/overlap.md), with and without overlap, and [this far off](../benchmarks/one-device.md).

## Measured times

They need a run, and the command `moonlet`. `plan.save("plan.system.moonlet")` and `gpu.save("my.constants")` write the files for it:

```bash
moonlet run plan.system.moonlet --random 1 --times > plan.times
moonlet show plan.system.moonlet --html plan.html --constants my.constants --times plan.times
```

The measured times are one run, and [those of this computer](../running/times.md): its CPU and its loopback network.

Both kinds can stand one above the other, and so can [several placements](compare.md), but only with estimates.

A plan with [several memories](memory-times.md) can have estimated times, but no measured ones: `moonlet run` only imitates its memories. [Named programs](../running/kinds.md) have only the order.
