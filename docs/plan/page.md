# See a plan in a browser

`moonlet show --html` writes a plan as one page. It shows when each device does what, and all that every device has at any moment:

```console
$ moonlet show examples/matmul-2-chips.system.moonlet --html two-chips.html
two-chips.html: open it in a browser
```

The page is one file with everything in it, to send to someone. It asks for nothing from outside.

<!-- page: two-chips.html -->
![The page: when the lines run, and at the chosen moment the values that each chip has, with the two that it reads and the one that it makes](../images/page.svg)

- **When.** Each device has a row for computing and one for each kind of link. At **step 1** the chips compute `chip:m1`, at **step 2** they communicate: `nvswitch:ar1`.
- **What every device has** at that moment. At **step 1** each chip reads its halves of `x` and `W`, and `y.p` fills.
- **Details.** Click on `y.p`, a value of **step 1**: which chip has what, and the shapes of the product.

`Play` moves the time. So do the left and right arrow keys, while held, and `W` and `S` zoom. `Step` goes to where a line begins or ends. `Keys` lists the rest. A click on a bar goes to the middle of its time, and frames what the line reads and makes. An address that ends in `#at=step 2`, or in `#at=3.2 µs` if there are times, opens the page at that moment.

## When

Devices that do the same share their rows. Without speeds, only the order is known, and every line is as wide as another. With a [file of speeds](../cost.md#the-constants), the page has estimated times, and with the output of `moonlet run --times`, measured ones:

```bash
moonlet run plan.system.moonlet --random 1 --times > plan.times
moonlet show plan.system.moonlet --html plan.html --constants my.constants --times plan.times
```

The estimate is that of [`moonlet-cost`](../cost/overlap.md), with and without overlap. The measured times are one run, on the computer that ran it. Both can stand one above the other. What the devices wait for, and several placements on one page: [Compare placements](compare.md).

A sign tells the [kinds of communication](communication.md) apart. A kind that Moonlet does not know has a general sign and its own name.

## What every device has

Below the times are the devices, in the levels of the topology, with every value in their memory at that moment. A value appears when a line begins to make it, fills while it is made or arrives, and goes after its last use. All values have the same scale.

What was loaded stays, so it is one line, such as `76 loaded`, that opens. A loaded value stands with the others while it is read. Of more than four devices, those that do the same are drawn as one.

| Looks like | Means |
|---|---|
| a filled part | the piece of this device: `/chip` |
| striped sheets, one behind the other | parts of a sum, which have to be added: `+chip` |
| a dashed outline | the part that is not made yet; in the details, a device that never has the value |
| a pale band | the [piece in time](../placements/in-pieces.md) that is computed now, of which each device has the full-coloured part |
| a crossed pattern | padding |

A side that would be too thin to see is drawn longer, and a very long one is cut off.

## Details of a value

A click on a value opens them, and they can stay open while the time goes on:

- which device has which piece
- **if it was computed**, the shapes that the line reads and makes. For a product, equal axes stand along each other, and the axis that is summed meets at the corner
- **if it was communicated**, what each device had before and after, and [why the line is there](why.md). With `--from`, that includes the line of the placement that asked for it

## Limits

- Every round of a loop is drawn: `a₃` is the `a` of [round 3](../placements/loops.md#rounds-that-overlap). More than 10000 lines are refused.
- Named programs, and values in a memory other than the default one, are refused with the reason.
- Every device that has another piece is drawn by itself. With 128 devices, the page is long.
- A plan with an instruction of your own is [drawn from Rust](../extending/communication.md).
