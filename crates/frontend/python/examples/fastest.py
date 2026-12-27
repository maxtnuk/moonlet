"""Several placements of one attention layer in the order of their estimated times. Nothing is run."""

from textwrap import shorten

from moonlet.cost import Hardware, estimate
from moonlet.errors import ModelError
from moonlet.model import Model
from moonlet.ops import dot, flatten, rename, softmax
from moonlet.placement import Placement
from moonlet.topology import Topology

# made-up numbers: measure those of your hardware
HARDWARE = Hardware(
    muls_per_s=1e14,
    memory_bytes_per_s=2e12,
    latency={"nvswitch": 1e-6},
    bytes_per_s={"softmax": 5e11},
)


def attention[tok, hidden, head, hd, all, t](
    x: {tok, hidden}, q: {hidden, head, hd}, v: {hidden, head, hd}, o: {all, hidden}
) -> {tok, hidden}:
    queries = dot(x, q, over=hidden)
    seen = rename(dot(x, v, over=hidden), tok, to=t)
    y = dot(softmax(dot(queries, seen, over=hd), over=t), seen, over=t)
    return dot(flatten(y, (head, hd), to=all), o, over=all)


if __name__ == "__main__":
    model = Model(attention, {"tok": 512, "hidden": 1024, "head": 8, "hd": 128, "all": 1024})
    p = Placement(model, Topology("chip").group("node", 4, "nvswitch", bw=900))
    found, refused = {}, {}
    for axis in ("tok", "hidden", "head", "hd", "all", "heads"):
        try:
            q = p | {"chip": axis}
            # the weights stay on the chips, so only the first run loads them
            found[axis] = estimate(q.compile(), HARDWARE, loaded=True)
        except ModelError as e:
            refused[axis] = shorten(e.problems[0].message, 80)
    print("one by one  overlapped  hidden")
    for axis, e in sorted(found.items(), key=lambda one: one[1].seconds):
        print(f"{e.seconds * 1e6:7.1f} µs  {e.overlapped * 1e6:7.1f} µs  {e.hidden:6.0%}  chip: {axis}")
    for axis, why in refused.items():
        print(f"refused: chip: {axis} ({why})")
