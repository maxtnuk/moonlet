# Write a compiler pass

The compiler is a list of passes, and a program of your own can put more between them. [`drop-unread`](../../examples/drop-unread) is a crate with a pass that removes instructions whose results nobody reads:

```rust
let mut passes = moonlet_compile::Pipeline::standard();
passes.insert_after("lower", drop_unread::DropUnread).unwrap();
```

A pass is a type with the trait `Pass`. This is all of it, from [`src/lib.rs`](../../examples/drop-unread/src/lib.rs):

```rust
impl Pass for DropUnread {
    type From = System;
    type To = System;

    fn name(&self) -> &str {
        "drop-unread"
    }

    fn run(&self, _: &Context, mut system: System) -> Result<(System, Vec<Problem>), Vec<Mistake>> {
        loop {
            let instrs = &system.program.instrs;
            let read = instrs.iter().flat_map(|p| p.instr.reads());
            let read: HashSet<ValueName> = read.chain(&system.returns).cloned().collect();
            let before = instrs.len();
            system.program.instrs.retain(|p| p.instr.outs().any(|v| read.contains(&v.name)));
            if system.program.instrs.len() == before {
                return Ok((system, vec![]));
            }
        }
    }
}
```

`From` and `To` are the kinds of IR before and after it. There are three: `Flat` (the model), `Divided` (what every device has) and `System` (the plan).

- **Before or after another pass:** `insert_before` and `insert_after` take its name. If the kinds do not fit there, this is an error. [`moonlet compile`](../commands/compile.md#passes) lists the passes.
- **Only a function:** `pass::from_fn("name", function)` is a pass too.
- **To run them,** give the `Pipeline` a `Context`, which has everything that does not change: placement, topology, instructions and the number of threads. The [README of moonlet-compile](../../crates/compiler/compile/README.md) has the lines.
- **After every pass the result is checked,** so a mistake is found where it was made. But a `Pipeline` does not compare the result with the model. Call `moonlet_same::same` with what it gives.
