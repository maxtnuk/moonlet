# Add a communication instruction

`reduce_scatter` gives every device only its own piece of a sum:

```
nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:12/chip, ffn:16} f64  after(chip:m1)
```

An [`op` line](definition.md) cannot say that, so it is a type in Rust that implements three traits ([`src/lib.rs`](../../examples/reduce-scatter/src/lib.rs)). `Instruction` says what the result must be, `Collective` who takes part, and `Exchange` what the devices send:

```rust
impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn expected_result(&self, op: &Op, inputs: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let x = State::of(inputs[0]);
        let digits = x.partial_over(level);
        let mut s = t.reduced(x, level)?;
        let Some(a) = s.axes.iter_mut().find(|a| a.name == *axis) else {
            t.bad(Rule::OP2, format!("the input has no axis `{axis}`"));
            return None;
        };
        a.split.extend(digits);
        Some(Expected::Exact(s))
    }
}

impl Collective for ReduceScatter {
    fn participants<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Pieces(op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l)))
    }

    fn check_topology(&self, line: &Line, t: &mut InferredResult) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

impl Exchange for ReduceScatter {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let (x, axis) = (inputs[0], m.axis(m.op.axis("axis")?)?);
        let mut shape = x.shape().to_vec();
        shape[axis] /= m.call.group.len();
        let mut pieces = vec![];
        if let Some((sum, others)) = net.gather(&m.call, x)?.split_first_mut() {
            for y in others {
                sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
            }
            let sum = m.call.format.round(sum.clone())?;
            for k in 0..m.call.group.len() {
                let mut cells: Vec<_> = shape.iter().map(|n| 0..*n).collect();
                cells[axis] = k * shape[axis]..(k + 1) * shape[axis];
                pieces.push(sum.block(&cells));
            }
        }
        Ok(vec![net.scatter(&m.call, &pieces, &shape)?])
    }
}

fn definition() -> ReduceScatter {
    ReduceScatter(Syntax::names("reduce_scatter", 1).attr("group", AttrKind::Level).attr("axis", AttrKind::Axis).attr("op", AttrKind::ReduceOp))
}
```

- **Put it into a table**: `let mut known = Instructions::standard(); known.add(definition())?;`. Pass the table to whatever reads a plan, such as `System::parse_with(file, text, &known)` and `moonlet_split::split_with(text, &known)`. `moonlet::ops::register` adds to a default table instead, which functions without `_with` use.
- **Add it to a backend**: `all.add_exchange(known.find("reduce_scatter").unwrap(), definition())`, where `all` is `moonlet_cpu::kernels()`. The `main` function is `moonlet_device::interpret_with(&all, &known)`.
- **Errors** can be of any type, also a text: `Err("…".into())`. The run stops with it, and the other devices are told.
- **Communication** goes through [`Transport`](../../crates/runtime/runtime/src/exchange/transport.rs), which has `send`, `recv`, `gather`, `scatter`, `all_reduce`, `all_gather`, `all_to_all` and others. A sum must be rounded before it is sent, with `m.call.format.round(sum)`.
- **The `moonlet` command cannot read such a file**, because it does not know the instruction. The error names the line and says what to do. Do the same from Rust, with the table:

| Command | In Rust |
|---|---|
| `check` | `System::parse_with`, then `System::verify` |
| `split` | `moonlet_split::split_with`, then `moonlet_device::write_folder` |
| `run` | `Parts::run_all`, or the device program itself |
| `build` | `moonlet_codegen::Sources::with_table`, then `Sources::build` |
| `show --html` | `moonlet_view::Page`, as in [`page.rs`](../../examples/reduce-scatter/examples/page.rs) |

From a text to its result ([`from-text.rs`](../../examples/reduce-scatter/examples/from-text.rs)):

```rust
    let files = moonlet_split::split_with(TEXT, &known)?;
    write_folder(parts, &files)?;
    …
    let folders = Folders { inputs, results: folder.join("results"), record: None, limit: Duration::from_secs(30) };
    let mut results = Parts::read_with(parts, &files, &known)?.run_all(parts, &folders, &backend())?;
```

```console
$ cargo run -q --manifest-path examples/reduce-scatter/Cargo.toml --example from-text -- scattered
y has the shape [12, 16]
$ cargo build -q --manifest-path examples/reduce-scatter/Cargo.toml --target-dir sort-target
$ sort-target/debug/reduce-scatter run scattered/parts --inputs scattered/inputs --results scattered-again
4 devices, one process each: 1708640 1708642 1708644 1708646
y : {tok:12/chip, ffn:16} f64 → scattered-again/y.npy
$ cmp scattered/results/y.npy scattered-again/y.npy
```

`run_all` starts the same program once more for every device, so its `main` function has to call `interpret_with` if the first argument is `run`. In a test, "the same program" would be the test: use `run_all_with` there, and `Start::Program(env!("CARGO_BIN_EXE_…").into())`, as [`tests/values.rs`](../../examples/reduce-scatter/tests/values.rs) does.

`load`, `send`, `move` and `loop` cannot be added to.
