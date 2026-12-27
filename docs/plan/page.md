# See a plan in a browser

`plan.show` writes a plan as one page. It shows when each device does what, and all that every device has at any moment. Here for one product, whose sum is divided over two chips:

```python
"""One matrix product, whose sum is divided over two chips."""

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def product[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {tok, out}:
    return dot(x, w, over=hidden)


model = build(product, {"tok": 8, "hidden": 4, "out": 16})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    compile(Placement(model, chips, {"chip": "hidden"})).show("product.html")
```

```console
$ cp crates/frontend/python/examples/product.py .
$ python product.py
```

<!-- page: product.html -->
![The page: when the lines run, and what each chip has at the chosen moment](../images/page.svg)

- **When.** Each device has a row for computing and one for each kind of link. At **step 1** the chips compute a `matmul`, at **step 2** they communicate: `all_reduce`.
- **What every device has** at that moment. At **step 1** each chip reads its halves of `x` and `w`, and `product` fills.
- **Details.** Click on `product`, a value of **step 1**: which chip has what, and the shapes of the product.

`Play` moves the time. So do the left and right arrow keys, while held, and `W` and `S` zoom. `Step` goes to where a line begins or ends. `Keys` lists the rest. A click on a bar frames what the line reads and makes. An address that ends in `#at=step 2` opens the page at that moment, also in a frame. `#at=3.2 µs&theme=dark` is for times, in dark colours.

## When

Devices that do the same share their rows. All bars are equally long, because without the speeds of your devices only the order is known. [With them](times.md), a bar is as long as its line takes.

A sign tells the [kinds of communication](communication.md) apart.

## What every device has

Below the times are the devices, in the levels of the topology, with every value in their memory at that moment. `chip 1 · device 3` is chip 1 of its node, and 3 in `print(plan)`. A value fills while it is made or arrives, and goes after its last use. All values have the same scale.

**What a line reads stands on the left, and what it makes on the right,** with one arrow between them. Below stands what is kept for a later line. In a narrow window, what a line makes stands below what it reads.

What was loaded stays, so it is one line, such as `76 loaded`, that opens. Of more than four devices, those that do the same are drawn as one, and so are three or more such nodes, with a button for all.

| Looks like | Means |
|---|---|
| a filled part | the piece of this device |
| striped sheets, one behind the other | parts of a sum, which have to be added |
| a dashed outline | the part that is not made yet; in the details, a device that never has the value |
| a pale band | the [piece in time](../placements/in-pieces.md) that is computed now, of which each device has the full-coloured part |
| a crossed pattern | padding: zeros that the compiler [added](../placements/uneven.md) |

A side that would be too thin to see is drawn longer, and a very long one is cut off.

Below its name, a value says [what is there of it](states.md):

| Words | Mean |
|---|---|
| *shape 4 of 8 × 4* | 4 of the 8 rows: a piece. An `all_gather` changes this line |
| *value 1 of 2 parts* | the numbers are one of two parts of a sum. An `all_reduce` changes this line |
| *value complete* | all is added up. A value that never was a part of a sum does not say it |

Of more than three axes, two or three are drawn, the divided ones first. If a shape is too long, each divided axis has a line with its name, such as *time 3 of 6*, and the others are counted: *+ 3 whole axes*.

## Details of a value

A click on a value opens them, and they can stay open while the time goes on:

- its name in the plan, such as `product.p`
- which device has which piece, such as `the cells ffn 13–24 and 1 of padding`
- **if it was computed**, the shapes that the line reads and makes. For a product, equal axes stand along each other, and the axis that is summed meets at the corner
- **if it was communicated**, what each device had before and after, and [why the line is there](why.md).

## Limits

- Every round of a loop is drawn: `a₃` is the `a` of [round 3](../placements/loops.md#rounds-that-overlap). More than 25000 lines are refused.
- [Named programs](../running/kinds.md) have only the order, no times. [Several memories](memory-times.md) have no measured times.
- A plan with an instruction of your own is [drawn from Rust](../extending/communication.md).
