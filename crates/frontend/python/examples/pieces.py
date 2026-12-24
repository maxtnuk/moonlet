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
