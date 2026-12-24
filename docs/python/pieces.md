# Find a number of pieces in Python

A placement can say that every device [computes an axis in pieces](../placements/in-pieces.md), so that it has something to do while a piece is on its way. The key is `time`, and the value has the number of pieces. `estimate` shows which number is good. This is [`examples/pieces.py`](../../crates/frontend/python/examples/pieces.py):

```python
"""Into how many pieces two chips cut the tokens, so that they compute while other pieces are on their way. Nothing is run."""

from moonlet.cost import Hardware, estimate
from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

# made-up numbers: measure those of your hardware
HARDWARE = Hardware(muls_per_s=1e14, memory_bytes_per_s=2e12, latency={"pcie": 5e-6})


def two_layers[tok, hidden, ffn](
    x: {tok, hidden}, u1: {hidden, ffn}, d1: {ffn, hidden}, u2: {hidden, ffn}, d2: {ffn, hidden}
) -> {tok, hidden}:
    h = dot(silu(dot(x, u1, over=hidden)), d1, over=ffn)
    return dot(silu(dot(h, u2, over=hidden)), d2, over=ffn)


if __name__ == "__main__":
    model = build(two_layers, {"tok": 4096, "hidden": 1024, "ffn": 4096})
    p = Placement(model, Topology("chip", node=Level(2, "pcie", bw=128)), {"chip": "ffn"})
    print("pieces  one by one  overlapped  hidden")
    for n in (1, 2, 4, 8, 16, 32):
        q = p | {"time": f"tok:{n}"} if n > 1 else p
        e = estimate(compile(q), HARDWARE, loaded=True)
        print(f"{n:6}  {e.seconds * 1e6:7.0f} µs  {e.overlapped * 1e6:7.0f} µs  {e.hidden:6.0%}")
```

```console
$ python crates/frontend/python/examples/pieces.py
pieces  one by one  overlapped  hidden
     1      683 µs      683 µs      0%
     2      726 µs      515 µs     75%
     4      746 µs      482 µs     88%
     8      786 µs      466 µs     94%
    16      892 µs      483 µs     97%
    32     1320 µs      747 µs     98%
```

More pieces hide more of the communication, but each one costs a latency and a `cut`. So `hidden` still grows when the time no longer gets shorter: compare `overlapped`.

`seconds` is the time on devices that do one line after the other, as those of `start` do. For them, pieces only cost time. Nothing here is measured. [What an estimate says](estimate.md).
