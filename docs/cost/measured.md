# How far off an estimate is

`Basic` against `moonlet run --times`: single instructions and products of two matrices on one desktop CPU and its loopback network, with constants fitted to that computer. Other programs were running, so the smallest of many times counts. This says nothing about a GPU or a real network.

**Which of two plans is faster?** Of 83 pairs of ways to split a product or a `softmax` that differed by more than 10 %, the estimated totals were right for 65, equal for 7 and wrong for 11. The plan with the lowest estimate took at most 1.5 times as long as the fastest one. Without `bytes_per_s.load` it was 63, 10 and 10, and 3.3 times.

- **Constants have to be measured.** With those of `example.constants` the compute times are up to 3000 times too short.
- **`softmax` and `silu` need a speed of their own.** They have no count of multiplications, and memory time alone was 11 and 4.5 times too short. With `bytes_per_s.softmax` and `bytes_per_s.silu` the estimates were within 2 % for `softmax` and 3 % for `silu` from 16384 cells on.
- **The shape of a `matmul` is not in the facts.** With 262144 multiplications each, 8×64×512 took 36 µs and 512×512×1 took 1396 µs, because that CPU is fast along the last axis of the result.
- **`load` of a piece that is scattered** over the file is not in the facts either. If its parts are more than 4 KiB apart, each of them is read by itself.
- **Element types.** The CPU computes everything in `f64` and rounds, so `f32` was slower there, not twice as fast.
- **Small instructions** take 1 to 2 µs however small they are, which is not in the formula.
