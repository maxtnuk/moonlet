# See a plan in a browser

`plan.show` writes a plan as one page. It shows when each device does what, and all that every device has at any moment. Here for one product, whose sum is divided over two chips:

```python
"""One matrix product, whose sum is divided over two chips."""

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def product[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {tok, out}:
    return dot(x, w, over=hidden)


model = build(product, {"tok": 8, "hidden": 4, "out": 16})
chips = Topology("chip", node=Level(2, "nvswitch"))

if __name__ == "__main__":
    compile(Placement(model, chips, {"chip": "hidden"})).show("product.html")
```

```console
$ cp crates/frontend/python/examples/product.py .
$ python product.py
```

The page is one file with everything in it, to send to someone.

<!-- page: product.html -->
![The page: when the lines run, and at the chosen moment the values that each chip has, with the two that it reads and the one that it makes](../images/page.svg)

- **When.** Each device has a row for computing and one for each kind of link. At **step 1** the chips compute a `matmul`, at **step 2** they communicate: `all_reduce`.
- **What every device has** at that moment. At **step 1** each chip reads its halves of `x` and `w`, and `product.p` fills.
- **Details.** Click on `product.p`, a value of **step 1**: which chip has what, and the shapes of the product.

`Play` moves the time. So do the left and right arrow keys, while held, and `W` and `S` zoom. `Step` goes to where a line begins or ends. `Keys` lists the rest. A click on a bar frames what the line reads and makes. An address that ends in `#at=step 2`, or in `#at=3.2 µs` if there are times, opens the page at that moment.

## When

Devices that do the same share their rows. How long a bar is depends on `Times`:

| Times | A bar is as long as |
|---|---|
| order only | every other one: nothing is known but the order |
| estimate | multiplications ÷ speed, or bytes ÷ speed of the memory, if that is longer. For communication, latency + bytes ÷ bandwidth |
| measured | the line took in a run |

The estimate needs [the speeds of your devices](../python/estimate.md#the-times-on-a-page): `plan.show("plan.html", hardware=gpu)`.

The measured times need a run, and the command `moonlet`. `plan.save("plan.system.moonlet")` and `gpu.save("my.constants")` write the files for it:

```bash
moonlet run plan.system.moonlet --random 1 --times > plan.times
moonlet show plan.system.moonlet --html plan.html --constants my.constants --times plan.times
```

The estimate is that of [`moonlet-cost`](../cost/overlap.md), with and without overlap, and [this far off](../cost/measured.md). The measured times are one run. Both can stand one above the other, and so can [several placements](compare.md).

A sign tells the [kinds of communication](communication.md) apart. A kind that Moonlet does not know has a general sign and its own name.

## What every device has

Below the times are the devices, in the levels of the topology, with every value in their memory at that moment. A value fills while it is made or arrives, and goes after its last use. All values have the same scale.

**What a line reads stands on the left, and what it makes on the right,** with one arrow between them. Below stands what is kept for a later line. In a narrow window, what a line makes stands below what it reads.

What was loaded stays, so it is one line, such as `76 loaded`, that opens. Of more than four devices, those that do the same are drawn as one.

| Looks like | Means |
|---|---|
| a filled part | the piece of this device |
| striped sheets, one behind the other | parts of a sum, which have to be added |
| a dashed outline | the part that is not made yet; in the details, a device that never has the value |
| a pale band | the [piece in time](../placements/in-pieces.md) that is computed now, of which each device has the full-coloured part |
| a crossed pattern | padding |

A side that would be too thin to see is drawn longer, and a very long one is cut off.

## Details of a value

A click on a value opens them, and they can stay open while the time goes on:

- which device has which piece
- **if it was computed**, the shapes that the line reads and makes. For a product, equal axes stand along each other, and the axis that is summed meets at the corner
- **if it was communicated**, what each device had before and after, and [why the line is there](why.md).

## Limits

- Every round of a loop is drawn: `a₃` is the `a` of [round 3](../placements/loops.md#rounds-that-overlap). More than 10000 lines are refused.
- [Several memories](memory.md#what-is-where) and [named programs](../running/kinds.md) have only the order, no times.
- Every device that has another piece is drawn by itself. With 128 devices, the page is long.
- A plan with an instruction of your own is [drawn from Rust](../extending/communication.md).
