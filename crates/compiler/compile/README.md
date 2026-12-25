# moonlet-compile

Makes a plan from a model, a topology and a **placement**, which says how the model is divided over the devices. It does what the placement says and looks for no better one.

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

- To write a placement: [Write a placement](../../../docs/placements.md).
- The options and the passes: [`moonlet compile`](../../../docs/commands/compile.md).
- To add a pass of your own: [Write a compiler pass](../../../docs/extending/pass.md).
- To find mistakes of the compiler: [moonlet-same](../same/README.md) compares the plan with the model. A `Pipeline` does not do that by itself.
