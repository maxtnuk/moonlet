# moonlet-cost

How long would each instruction of a plan take on your hardware? This crate and its command compute **facts** about every instruction, such as its bytes and the links that it crosses, and a model turns the facts into times.

## Writing a model

Implement the two functions of `CostModel`. This crate needs no changes:

```rust
use moonlet_cost::*;

struct Mine;
impl CostModel for Mine {
    fn compute_time(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        Ok(f.muls.ok_or("no multiplication count")? as f64 / 1e14)
    }
    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(f.slowest(f.bytes_in as f64)?) // the link that finishes last: bytes × sharing ÷ bandwidth
    }
}
```

Without Rust, a program can read the facts as JSON:

```bash
moonlet-cost --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py
```

- To estimate which of two placements is faster: [Estimate the cost](../../../docs/cost.md).
- How far off the estimates are: [Benchmarks](../../../docs/benchmarks.md).
- The two models that are here: [Formulas for estimates](../../../docs/cost/models.md).
- What is counted: [Facts about every instruction](../../../docs/cost/facts.md).
- A model that prints its table: [`tree.rs`](examples/tree.rs).
