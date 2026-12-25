# Formulas for estimates

| | communication | compute |
|---|---|---|
| `Basic` | latency + bytes × `sharing` ÷ bandwidth. Bytes as in `Ring`. Latency once per instruction, the largest among the link kinds crossed | the longer of multiplication time and memory time, which with several memories is that of the slowest, or bytes ÷ `bytes_per_s.<instruction>` if the constants have that line. For a `softmax`, a copy of [`bytes_permuted`](facts.md) is added. **This is what PyTorch does,** and not a property of the hardware: another program may not need the copy. `steps` × `step.<instruction>`, if the constants have that line, and `start` are added to either, but not to `load`, which has no time without a speed of its own. A value that goes to another memory takes its bytes ÷ the bandwidth between the two, or for a `pad` or `trim` bytes ÷ `bytes_per_s.<instruction>` if that is longer, and `start` |
| `Ring` | no latency. `all_reduce` with `order=any` or two devices 2(k−1)/k·S, `all_gather` (k−1)/k·S, where S is the size of the value (after gathering, for `all_gather`). Half of that on a `ring` of three or more, and 2/k·S and 1/k·S with `full`. `all_to_all` (k−1)/k²·S, and 1/k²·S with `full`; on a `line`, and where the [shape](facts.md) is missing, ⌊k/2⌋·⌈k/2⌉/k²·S, and on a `ring` of three or more ½·⌊k²/4⌋/k²·S, because pieces pass other devices. `all_reduce` of three or more devices with a list as its order: [see below](#a-promised-order-costs-more). No formula for the others | not covered |
| `examples/tree.rs` | reduces and broadcasts along a binary tree, whatever the order | not covered |
| `examples/model.py` | same form as `Basic`, reads only JSON | not covered |

Why the shape changes the bytes: through a switch or on a `line` the data goes round one ring (on a line, the way back takes the other direction of the same links); a `ring` carries two, one in each direction, with half of the data each; with `full`, each device sends its 1/k share straight to each other one.

## A promised order costs more

`moonlet compile` writes a list such as `order=[0 1 2 3]` on every sum, so the slower way is the default. To keep a list, `moonlet run` lets the first device of the group receive all values, add them, and send the sum to each other device. One direction of its link then carries (k−1)·S bytes. With 4 devices and S = 1024 bytes that is 3072 bytes for a list, and 1536 for `order=any` in a ring. So if the last digits do not matter, write `order=any`.

On a `ring` the busiest link carries ⌊k/2⌋·S, with `full` S. Two devices add in only one way, and a switch that adds (`switch_reduce`) has the same estimate for every order.

- **The bytes are counted, not timed.** A test counts those of 4 devices over TCP: 3072 for a list, as in the formula.
- **The ring is that of a transport that has one.** The collectives that come with `Transport` gather at the first device for `order=any` too, and the same test counts 3072 there. So 1536 is only right for a transport whose own `all_reduce` is a ring. `all_gather` also goes through the first device there, but its estimate is always that of a ring.
- **It can take up to twice as long.** The first device sends the sum after it has received all values, so the two directions of its link are not busy at the same time. The formula counts one direction.
- **In a group over several levels** all links are taken to carry as much as the one at the first device. A link between two nodes carries less.
