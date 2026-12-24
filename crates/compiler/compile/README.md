# moonlet-compile

From a model and a **placement**, which says how the model is divided over the devices, to a plan. It does what the placement says and looks for no better one.

| You want to | Read |
|---|---|
| write a placement | [Write a placement](../../../docs/placements.md), with a page for each kind of line |
| know the options and the passes | [`moonlet compile`](../../../docs/commands/compile.md) |
| add a pass | [Write a compiler pass](../../../docs/extending/pass.md) |

## In Rust

A `Context` has everything that does not change: placement, topology, instructions, number of threads. A `Pipeline` has the passes.

```rust
use moonlet_compile::{Context, Ir, Pipeline};

let model = moonlet_logical::File::parse("f(x : {t:8}):\n  return silu(x)\n").unwrap();
let (flat, _) = moonlet_logical::flatten(&model, Default::default()).unwrap();
let topology = moonlet::Topology::parse("g.topo.moonlet", "level chip device\nlevel node = chip × 4  nvswitch bw=900\n").unwrap();
let cx = Context::new("place f on G:\n  chip: t\n".parse().unwrap(), topology);
let done = Pipeline::standard().run(&cx, flat, None).unwrap();
let Ir::System(system) = done.ir else { unreachable!() };
assert!(system.to_string().contains("all_gather"));
```

- **Three kinds of IR:** `Flat` (the model), `Divided` (what every device has) and `moonlet::System` (the file). A pass goes from one kind to the same or another one.
- **Passes of your own** go before or after one with a given name; if the kinds do not fit, this is an error. A pass is a type with the trait `Pass`, or only a function: `pass::from_fn("name", function)`. After every pass the result is checked. [`examples/drop-unread`](../../../examples/drop-unread) is a crate with such a pass.
- **A `Pipeline` does not compare the result with the model.** Call `moonlet_same::same` with what it gives.
- **`Placement::bind`** gives only the `Plan`, how a placement divides the inputs.
- **`Done::gathers`** has what was gathered, with the numbers.
- **`why::Why`** says why a line of a plan communicates, as `moonlet show <plan> <line>` prints it. The plan can be from anywhere.
- **`Failure::Problems`** has a `Mistake` for each problem: a `Problem`, and which of the two files it is in. A `Flat` that was not made from a text has no lines; then the message alone says which step it is.
- Nothing is global, inputs are never changed, and all types can go to other threads.
