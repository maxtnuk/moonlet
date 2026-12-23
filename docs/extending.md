# Extending

How to add an instruction, an element type, a kind of device, a transport, a compiler pass or a crate, and how to use Moonlet as a library. The crates that are here stay as they are, but the `moonlet` command cannot use everything that you add. Each part says where that is so.

## An instruction

The parser, the verifier, `split`, `join`, the cost count and the runtime know instructions only by their answers to a few questions, so a new one needs no change in them. Two examples are crates of their own: [`sort-top-k`](../examples/sort-top-k) adds `sort` and `top_k`, which every device computes alone, and [`reduce-scatter`](../examples/reduce-scatter) adds [a communication instruction](#a-communication-instruction).

An instruction that is computed needs only a definition, which is one line: its operands, its attributes, and what happens to each axis if it is split.

**1. Write the definition into the file.** `whole over` says that the sorted axis must be in one piece; all others, `*`, can be split. Here `hidden` is split, so an `all_gather` comes first ([`sort-split-hidden.system.moonlet`](../examples/sort-top-k/systems/sort-split-hidden.system.moonlet)):

```
op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:5, hidden:8/chip} f64
  nvswitch:ag1: all_gather x group=chip axis=hidden order=[0 1 2 3] → x.g : {tok:5, hidden:8} f64 ^  after(chip:ld1)
  chip:s1: sort x.g[tok, hidden] over=hidden → y : {tok:5, hidden:8} f64 ^  after(nvswitch:ag1)
  return y
```

This syntax is provisional ([SPEC 1.5](../SPEC.md#15-instructions-that-a-file-defines-provisional)). `moonlet check` can already check the file. Without a definition, or with a split axis that must be whole, it says so, with the line. An instruction can also have numbers, `n=number` for whole ones and `eps=decimal` for others: `clip x{*} low=decimal high=decimal → {*}`. A result can say its [element type](../SPEC.md#38-element-types), `less a{*}, b{*} → {*} i32`; otherwise it has that of the operands.

**2. Write the computation** and add it to a backend by its name ([`src/lib.rs`](../examples/sort-top-k/src/lib.rs), [`src/main.rs`](../examples/sort-top-k/src/main.rs)):

```rust
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";

/// The CPU backend, with `sort` and `top_k` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&*c.read(0, x)?, over(c.op)?)])).expect("a new name");
    …
    all
}
```

```rust
fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
```

`Compute` says what the device has to do with the line: `c.read(0, x)` gives the cells of the first operand that it reads, and `c.fill_padding` writes the 0 of the padded cells. `moonlet_runtime::AxisLines` finds the cells along one axis, whatever axes stand before and after it. `def` and `over` are short functions of the example, which read the line and its attribute.

This is a part of the file. For a program that builds, copy the folder [`examples/sort-top-k`](../examples/sort-top-k): its [`Cargo.toml`](../examples/sort-top-k/Cargo.toml) has the crates that are needed, and somewhere else only their paths are different.

**3. Test the definition.** `moonlet_runtime::check_rules` splits every axis of small random inputs, computes the pieces alone, and compares with the undivided result. It pads axes too: padded cells of a result must be 0, which `fill_padding` does. A `sort` that claims `keep over` is found this way ([`tests/values.rs`](../examples/sort-top-k/tests/values.rs)). No other tool can notice a wrong definition.

**4. Run it:**

```console
$ moonlet split examples/sort-top-k/systems/sort-split-hidden.system.moonlet -o sort-parts
sort-parts: p0.prog run.plan system.moonlet
$ cargo build -q --manifest-path examples/sort-top-k/Cargo.toml --target-dir sort-target
$ moonlet run sort-parts --inputs examples/sort-top-k/inputs --results sort-out --device-program chip=sort-target/debug/sort-top-k
4 devices, one process each: 1708632 1708634 1708636 1708638
y : {tok:5, hidden:8} f64 ^ → sort-out/y.npy
$ python3 -c "
> import numpy as np
> x, y = np.load('examples/sort-top-k/inputs/x.npy'), np.load('sort-out/y.npy')
> print((y == np.sort(x)).all())"
True
```

A backend that does not have an instruction refuses the program before the run, with a list of what is missing.

- **Executables.** `moonlet build` has only the standard instructions. A program of your own can add functions that write source for others, with `moonlet_codegen::Emitters` and `sources_with`, as the example does.
- **Rules that cannot be written** in an `op` line, for instructions like `lookup` or `pad`, are Rust functions: `OpDef::with_code` and `moonlet::ops::register`. Then every program that reads the file must register them, and the `moonlet` command cannot read it.

- **What happens to the numbers**: without an answer, they count as computed. `OpDef::with` tells tools more, in a `ForTools`: `exact` says that none is rounded, as in `sort`, so that `moonlet compare` allows no more than it needs to, and `cells_of: Some(0)` that the cells are those of the first operand. An instruction that is a type of its own answers `Instruction::for_tools`. The verifier reads none of this.

A [model](../crates/frontend/logical/README.md#operations-of-your-own) can have the same line, and then call `sort(x, over=…)`. `moonlet compile` places it by its definition and writes the line into the system file ([`strongest.logical.moonlet`](../examples/sort-top-k/models/strongest.logical.moonlet)). In Python, the definition stands [above a function](../crates/frontend/python/README.md#operations-of-your-own): `@op("x{*, over} -> {*, over} whole over")`.

### Say only what happens to the axes

A definition does not say what is computed, so the verifier can check an instruction that nothing here can compute. This is a convolution of images `x` with filters `f` ([`conv-2-chips.system.moonlet`](../examples/conv-2-chips.system.moonlet)):

```
op conv x{*, in, h, w}, f{in, out, a, b} → {*, out, oh, ow} keep out, sum in, whole h, whole w, whole a, whole b, oh ≤ h, ow ≤ w
```

```console
$ moonlet check examples/conv-2-chips.system.moonlet
examples/conv-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

| Split axis | Is it allowed? |
|---|---|
| the images (`*`), or the filters, `out` | yes, and the result is split the same way |
| the channels, `in` | yes, and the result is a partial sum, so an `all_reduce` follows, as in this file |
| the rows, `h` | no: `conv: axis row must exist and be neither split nor padded` |

An operand can be a partial sum only if the definition says `linear`. `linear x, linear f` at the end of the line above would allow it for either of the two: with parts of the sum `x`, a convolution gives parts of the sum of the results. An addition says `linear (a, b)`, because both must be partial sums. `check_rules` tests this too.

The [standard instructions](../SPEC.md#33-compute-instructions-input-state--output-state) such as `matmul` and `softmax` are written in the same way, and checked with the same rules, OP1 and OP2. What a definition cannot say:

- **Neighbours.** A device with some of the rows would need a few rows of the next one. There is no rule for that, so `h` is whole.
- **Exact sizes.** `oh ≤ h` only says that the result is not larger. 8 rows and a filter of 3 give 6, but 7 is accepted too.
- **The order of the axes.** The result has the axes of `x`, then the new ones of `f`, however the definition lists them. A new axis is where the old one was.
- **Whether it is true.** The rules are a claim of whoever writes them. `check_rules` tests them if there is an implementation (step 3 above).

## An element type

The parser, the verifier, `split` and `join` know an element type such as `bf16` only by its answers to a few questions ([SPEC 3.8](../SPEC.md#38-element-types)), so a new one is one type with the trait `DType` ([`element_type.rs`](../crates/moonlet/examples/element_type.rs)):

```rust
/// 4-bit numbers. 8 neighbours share a scale of one byte.
struct Grouped4;

impl DType for Grouped4 {
    fn name(&self) -> &str {
        "grouped4"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / 8
    }

    fn block(&self) -> usize {
        8
    }

    fn adds(&self) -> bool {
        false
    }

    fn precision(&self) -> Precision {
        Precision::Digits(3)
    }
}
```

After `moonlet::dtype::register(Grouped4)`, `W : {hidden:4096, ffn:16384/chip} grouped4(hidden)` can be read, and a split that cuts a group, or a partial sum in this type, is a violation. `register` adds it for the whole program; `Instructions::dtypes_mut` adds it to one table, for the functions that end in `_with`.

To compute with it, a device program also has to know how the cells become bytes and come back. That is the trait `moonlet_runtime::Codec`, with `encode`, which rounds, and `decode`; `along` is the position of the axis with the groups. `Kernels::add_codec(Grouped4, Grouped4)` adds it to a backend. Nothing else changes: a backend computes in `f64`, and the executor rounds the results. A complete one is the example [`nvfp4`](../examples/nvfp4): 4 bits for a cell, a scale for each 16 cells, and one for the whole value. What is decoded must stay the same when it is encoded again, because a value can be stored more than once. A type without a 0 works too, but a padded value cannot have it: the run is refused before it starts.

The `moonlet` command and the executables of `moonlet build` know only the standard types.

## A kind of memory

A line such as `memory scratch of core  scratchpad size=512KiB  from dram` names a kind of memory ([SPEC 1.2](../SPEC.md#12-the-system-file)). The verifier asks it who fills the memory, which keys its line can have, and how many bytes a piece takes there. A new kind is a type with the trait `moonlet::memory::MemoryKind`, and `moonlet::memory::register` or `Instructions::memories_mut` adds it, as for element types. The documentation of `moonlet::memory` has a complete one, whose rows start on a new line of the memory.

## A communication instruction

`reduce_scatter` gives every device only its own piece of a sum:

```
nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:12/chip, ffn:16} f64  after(chip:m1)
```

An `op` line cannot say that, so it is a type in Rust that implements three traits ([`src/lib.rs`](../examples/reduce-scatter/src/lib.rs)). `Instruction` says what the result must be, `Collective` who takes part, and `Exchange` what the devices send:

```rust
impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let x = State::of(inputs[0]);
        let digits = x.partial_over(level);
        let mut s = t.reduced(x, level)?;
        let Some(a) = s.axes.iter_mut().find(|a| a.name == *axis) else {
            t.bad(Rule::OP2, format!("the input has no axis {axis}"));
            return None;
        };
        a.split.extend(digits);
        Some(Expected::Exact(s))
    }
}

impl Collective for ReduceScatter {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        Party::Pieces(op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l)))
    }

    fn check_topology(&self, line: &Line, t: &mut Transfer) {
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

- **Put it into a table**: `let mut known = Instructions::standard(); known.add(definition())?;`. Pass the table to whatever reads a system, such as `System::parse_with(file, text, &known)` and `moonlet_split::split_with(text, &known)`. It is a plain value that threads can share. `moonlet::ops::register` adds to a default table instead, which functions without `_with` use.
- **Add it to a backend**: `all.add_exchange(known.find("reduce_scatter").unwrap(), definition())`, where `all` is `moonlet_cpu::kernels()`. The `main` function is `moonlet_device::interpret_with(&all, &known)`.
- **Errors** can be of any type: `?` works on all of them, and so does a text, as in `Err("…".into())`. The run stops with that text, and the other devices are told too.
- **Communication** goes through `Transport`: `send`, `recv`, `send_all`, `gather`, `scatter`, `all_reduce`, `all_reduce_in` and `all_gather`. A transport has to implement only the first two (and `stop`); it can override the others if it has something faster. A library that does not promise an order of adding belongs in `all_reduce`, which is used for `order=any`; `all_reduce_in` keeps the order of the text. What is sent must be a number of the element type, so a sum is rounded first, with `m.call.format.round(sum)`.
- **The `moonlet` command cannot read such a file**, because it does not know the instruction. The error names the line and says what to do. Do the same from Rust, with the table:

| Command | In Rust |
|---|---|
| `check` | `System::parse_with`, then `moonlet::verify::verify_system` |
| `split` | `moonlet_split::split_with`, then `moonlet_device::write_folder` |
| `run` | `Parts::run_all`, or the device program itself |
| `build` | `moonlet_codegen::sources_from`, then `moonlet_codegen::build` |

From a text to its result ([`from-text.rs`](../examples/reduce-scatter/examples/from-text.rs)):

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

`run_all` starts the same program once more for every device, so its `main` function has to call `interpret_with` if the first argument is `run`. A device program that does nothing else can also run all devices by itself: leave out `--device`, and it takes the arguments of `moonlet run` and prints the same.

In a test, "the same program" would be the test. Use `run_all_with` there, and `Start::Program(env!("CARGO_BIN_EXE_…").into())`. The tests of the example do that ([`tests/values.rs`](../examples/reduce-scatter/tests/values.rs)), and compare four processes with the undivided product, and with `all_reduce` followed by cutting.

`load`, `send`, `move` and `loop` cannot be added to. They are the structure of a program: where values enter, how they get from one group or program to another, and which lines are repeated.

## A backend

A *backend* computes on one kind of device. It is a crate that implements [`moonlet_runtime::Backend`](../crates/runtime/runtime/src/compute/backend.rs): its name, whether it can execute an instruction, and the execution. Its `main` is one line, `moonlet_device::interpret(&MyBackend)`.

Every backend must leave 0 in the padded cells of a result, because later instructions rely on it ([SPEC 3.3](../SPEC.md#33-compute-instructions-input-state--output-state)). No run checks this, but `check_rules` does with small values.

Give the program to `moonlet run` with `--device-program <kind>=<file>` ([Running](running.md#different-kinds-of-devices)). To add only some instructions to the CPU backend, start from `moonlet_cpu::kernels()` as [above](#an-instruction).

### A backend with memory of its own

A `Backend` gets its inputs from the memory of the host and returns its results there. If the values are to stay in the memory of the device, as on a GPU, implement [`moonlet_runtime::Device`](../crates/runtime/runtime/src/store/device.rs) instead. Its `open` gives a `Store`, the memory for one run:

| Function | What it does |
|---|---|
| `make`, `free` | finds a place for a value, in the memory that is asked for; the value is not needed any more |
| `write`, `read` | copies from the host, and to it |
| `run` | executes one instruction from places to places |
| `copy` | copies within the device, also between its memories. Without it, copies go through the host |
| `clear` | writes 0 into cells of a place. Without it, the zeros come from the host |
| `strided` | whether `run` can use cells that are not neighbours. Without it, the executor copies them first |
| `add` | adds one place to another and rounds, for the sums of a [loop](running.md#loops-over-pieces). Without it, they go through the host |
| `over` | the operands whose place the result can take. Without it, every result gets a new place |

The executor decides what is where. A place is a [`View`](../crates/runtime/runtime/src/store/device.rs): a buffer, the first cell, and for each axis its size and how far apart neighbours are. The device never sees:

- **padding**: the views have only the actual cells, and the executor writes the 0s with `clear`;
- **instructions that only move cells**: `copy`, `rename`, `unflatten`, `flatten`, `select`, `cut`, `pad`, `trim` give another view of the same cells, or a copy if the result has padding or needs another order. `join` is a copy for each operand;
- **communication**: values that go to another device are read, sent, and written there.

Before a run starts, `Device::supports` is asked about every instruction. If the answer depends on sizes, `Compute::shapes` gives those that `run` will get. Where the cells will be, and how far apart, is known only in `run`.

[`f32-memory`](../examples/f32-memory) is such a device. Its memory is a `Vec<f32>` for each value, so it runs on every computer. Here is its `add`; along an axis that an operand does not have, `over` uses the same cell again:

```rust
fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
    let y = &y[0];
    let over = |k: usize, axes: &[Along]| -> Result<Vec<f32>, Reason> { Ok(self.cells(&x[k].over(axes)?).collect()) };
    let made: Vec<f32> = match c.op.mnemonic() {
        "add" => over(0, &y.axes)?.iter().zip(over(1, &y.axes)?).map(|(a, b)| a + b).collect(),
        …
    };
    self.put(y, made);
    Ok(())
}
```

For `add`, `over` says `[0, 1]`: a cell of the result can be written where that cell of an operand is. The executor uses the first of these operands that nobody reads later, under any name, and that has the same type and shape and is in the same memory.

Such a device computes in the types of its memory, so its last digits differ from those of the CPU backend. `codec` says which element types it has: `f32-memory` refuses a program with an `f64` before it starts. `check_rules` takes a `Device` too, and allows differences that fit the element type.

**Several memories.** A topology can give a device more than one ([SPEC 3.10](../SPEC.md#310-memory-provisional)). `Device::memories` says the names of those besides the default one, and a program with a value in another is refused before it starts. The names are chosen by whoever writes the topology, so a device should get them when it is made: `Single::with("scratch", 512 << 10)`. Then:

- `open` gets a `Share` for every `memory` line of the topology: the line, and how many devices share this memory. `Share::bytes` is the size divided by that number, which is what this device may use. `Share::find(shares, None)` is the default memory. `share.room(used, more)` is an error with the name and the size of the memory if a value has no room. A device also keeps to what it really has, if that is less. Without `memory` lines there are no shares. A value that is larger than the share all by itself is refused before the start, without asking the device.
- `make` is told the memory in `room.memory`. If it finds no place, the run stops with its error, and the other devices are told. The verifier has only added up the values (ME4), so this can happen to a program without violations.
- The executor copies whenever a value goes into another memory, also in `pad` and `trim`. A part of a value in a memory with a name is copied too, so that the rest does not stay there longer than the verifier counted.
- Whether an instruction may read a memory is for the device to say. `f32-memory` computes `matmul`, `mul` and `add` only in its second memory, if it has one. It refuses other programs before they start, and looks again at where the values are when it computes.

Its second memory is one `Vec<f32>` of a fixed size. The program `f32-scratch` of the example is a device with one: `--device-program core=<file>`.

A `Backend` without memory of its own can say yes to `imitates_memories`, as the CPU backend and the table `moonlet_cpu::kernels` do (`Kernels::imitate_memories`): then every value is in the memory of the host, whatever its type says. The results are right, but its user should be told that the sizes and times are not.

Not yet possible: communication without the host.

## A transport

A *transport* is a way to communicate. It is a crate that implements [`moonlet_runtime::Transport`](../crates/runtime/runtime/src/exchange/transport.rs). The command-line tool always uses `moonlet-tcp`, and there is no option to choose yet.

## A compiler pass

The compiler is a list of passes, and a program of your own can put more between them. [`drop-unread`](../examples/drop-unread) is a crate with a pass that removes instructions whose results nobody reads:

```rust
let mut passes = moonlet_compile::Pipeline::standard();
passes.insert_after("lower", drop_unread::DropUnread).unwrap();
```

[moonlet-compile](../crates/compiler/compile/README.md#in-rust) says which kinds of IR there are between the passes.

## Using the library

```toml
[dependencies]
moonlet = { path = "<the repository>/crates/moonlet" }
```

[`inspect.rs`](../crates/moonlet/examples/inspect.rs) reads an IR file, checks it, and prints what each binary does. The main part:

```rust
    let system = System::parse(&path, &text)?;
    …
    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = verify_system(&system)?;
```

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.system.moonlet
chip: load makes x : {tok:8, hidden:4/chip} f64
chip: load makes W : {hidden:4/chip, ffn:16} f64
chip: matmul makes y.p : {tok:8, ffn:16} f64 +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} f64 ^
returns y, 0 violations
```

To generate IR, build the types and print them; `System::new` puts the instructions in canonical order. `verify::transfer` gives the output state of an instruction from the types of its inputs. `cargo doc --open` shows the full API.

## The crates

```text
crates/
  moonlet/    the IR: types, parser, printer, topology, verifier
  frontend/   writing a model, and reading it
    logical/  reads, checks and flattens logical files
    python/   the Python package, which writes logical files
  compiler/   making the programs of the devices
    compile/  model, topology and placement → system
    same/     does a system compute what its model says?
    follow/   did a PyTorch program do what a system says?
    split/    system → one program for each device
    cost/     facts per instruction, estimated times
  runtime/    the process of a device
    runtime/  runs one device program; interfaces Backend, Device and Transport
    device/   everything around the program: options, meeting, results
    tcp/      a transport: TCP on one computer
  backend/    computing on one kind of device
    cpu/      a backend: all compute instructions, as plain loops
    codegen/  device programs → Rust source and executables
  tools/      the command-line tools
  utils/      small helpers that several crates share
```

The package in `crates/backend/cpu` is `moonlet-cpu`, and so on; those of `crates/tools` and `crates/utils` are `moonlet-tools` and `moonlet-utils`. The folders around them are not crates: they only say what belongs together.

`moonlet` knows nothing about the others. `moonlet-logical` takes names, numbers and element types from it, and `moonlet-compile` joins the two. `moonlet-same` needs these two as well, but not the compiler, whose mistakes it finds. `moonlet-follow` compares logs with the expressions of `moonlet-same`, and the groups with those of `moonlet-split`. `moonlet-split` needs only `moonlet`, and `moonlet-runtime` needs both. `moonlet-cpu` and `moonlet-tcp` implement its interfaces, so another backend or transport can take their place. Generated source depends only on `moonlet-device`, and a program for another kind of device needs it too. Nothing should depend on `moonlet-tools`. `moonlet-utils` is the opposite: it depends on nothing and does not know what a program is. What belongs to a type of `moonlet` is a method of it, not a helper there.

To add a crate:

1. Create `crates/<group>/<name>/` and call the package `moonlet-<name>`. The workspace includes everything in the four groups.
2. In its `Cargo.toml`, take the shared fields (`version.workspace = true`, and the same for `edition`, `rust-version`, `license` and `publish`) and depend on the core with `moonlet.workspace = true`.
3. Copy `LICENSE` into it, so that a packaged crate contains it. Give it a short `README.md` of its own.

The libraries from outside are `winnow` for the parsers, `smol_str` for short names, `rayon` for the threads of the compiler, and `pyo3` for the Python package.

Before a change goes in, all tests have to pass:

```bash
cargo nextest run --workspace  # https://nexte.st; or: cargo test --workspace
```

Possible future crates are more backends and transports, or a bridge to MLIR. None of them exists.
