# Moonlet

**Many small pieces, one orbit. An IR for programs split across many devices.**

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

[한국어](README.ko.md) · [Specification](SPEC.md)

## What it is for

A large tensor program that runs on many devices is cut into pieces: each device holds a part of every matrix, and the devices exchange partial results over links of different speeds. The decisions about who holds what, and when data moves, are usually buried in library calls and compiler passes. A wrong one often still runs and gives wrong numbers.

Moonlet is a text format (an intermediate representation, IR) that writes these decisions down:

- **Which part of the machine does what.** Each instruction belongs to a *binary*: the chip, or a kind of link such as `nvswitch` or `ib`.
- **What every value is on every device.** Each value has a type that says how it is split, whether it is still a partial sum, and which devices hold copies.
- **What waits for what.** Only the explicit `after(…)` orders execution.

A verifier then finds mistakes such as a forgotten reduction, pieces that do not match, or a missing dependency, without running anything.

## An example

`y = x · W`, where the axis `hidden` is split over two chips ([`examples/matmul-2-chips.ir`](examples/matmul-2-chips.ir)):

```
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16}
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} ^  after(chip:m1)
  return y
```

| Line | Meaning |
|---|---|
| `level chip device` | The things that compute are called `chip`. |
| `level node = chip × 2  nvswitch bw=900` | A node has two chips, joined by `nvswitch` links of 900 GB/s in each direction. |
| `chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}` | Every chip reads its own piece of `x` from outside. `x` has 8 × 4 cells in total. `/chip` means that `hidden` is split over the chips, so each chip holds 8 × 2 cells. |
| `chip:ld2: load W …` | The same for `W`: each chip holds 2 of the 4 rows. |
| `chip:m1: matmul … contract=hidden → y.p : {…} +chip` | Every chip multiplies its pieces and sums over the part of `hidden` that it has. The result has the full shape, but it is only a part of the sum. `+chip` says so: adding over the chips gives the real value. `after(…)` says that both loads must have finished. |
| `nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {…} ^` | The nvswitch links add the parts of the two chips. `^` means that every chip now has the same whole value. |
| `return y` | The result of the program. |

## Build

You need Rust 1.85 or newer. The only library used is the parser `winnow`. Moonlet is not on crates.io; build it from this folder.

```bash
cargo build --workspace
cargo nextest run --workspace  # https://nexte.st; or: cargo test --workspace
cargo install --path crates/tools     # optional: puts moonlet on your PATH
```

## Using the tools

`moonlet check` reads a file, checks that it prints back unchanged, and applies all rules of the [specification](SPEC.md). Without installing, run it as `cargo run -q --bin moonlet -- check …`.

```console
$ moonlet check examples/matmul-2-chips.ir
examples/matmul-2-chips.ir: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

In [`examples/matmul-2-chips-broken.ir`](examples/matmul-2-chips-broken.ir), the `matmul` claims that its result is already whole (`^` instead of `+chip`):

```console
$ moonlet check examples/matmul-2-chips-broken.ir
examples/matmul-2-chips-broken.ir: 4 instructions, 2 violations, 0 notes
  violation MM2  chip:m1 (line 8): the output must be {tok:8, ffn:16} +chip, found {tok:8, ffn:16} ^
  violation AR1  nvswitch:ar1 (line 9): the input must have +chip, the partial sum to reduce: {tok:8, ffn:16}
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 2, "rules": {"MM2": 1, "AR1": 1}}, "notes": {"n": 0, "rules": {}}}
```

`MM2` and `AR1` are rules of the specification. *Notes* are points on which the specification is undecided. The exit code is 0 without violations, 1 with violations or text that cannot be read, and 2 for wrong usage.

| Tool | Purpose |
|---|---|
| `moonlet check` | check system IR files |
| `moonlet topo` | print a topology file in canonical form, with its levels and binaries |
| `moonlet logical` | check a model written as functions, before it is placed on devices, and print it with one computation per line ([README](crates/frontend/logical/README.md)) |
| `moonlet compile` | make a system file from a model, a topology and a placement ([README](crates/compiler/compile/README.md)) |
| `moonlet split`, `moonlet join` | write one program per device, and check that such programs join back to the system file |
| `moonlet build` | make an executable from each such program |
| `moonlet run` | run such programs, one process per device, or one device alone |
| `moonlet compare` | run a changed system and its reference, and compare the results |
| `moonlet time` | measure how long each instruction takes, on this computer |
| `moonlet-cost` | count bytes, multiplications and links per instruction, and estimate times with a model you supply ([README](crates/compiler/cost/README.md)) |

### One program per device

`moonlet split` writes what each device has to do. Both chips of the example do the same, so there is one program; in a pipeline there are several. `run.plan` says which device runs which.

```console
$ moonlet split examples/matmul-2-chips.ir -o parts
parts: p0.prog run.plan system.ir
$ cat parts/p0.prog
moonlet device program (provisional)
source fnv1a64:8fa22ec57f2fea4f
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16}
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} ^  after(chip:m1)
  return y
$ cat parts/run.plan
moonlet run plan (provisional)
source fnv1a64:8fa22ec57f2fea4f
device 0 chip:0 runs p0
device 1 chip:1 runs p0
$ moonlet join parts | cmp - examples/matmul-2-chips.ir && echo same
same
```

`moonlet join` does not trust the folder: it checks every file against `system.ir` and prints the system text put together from the programs. The files are generated and not meant to be edited. Their format is provisional ([SPEC 8](SPEC.md)).

### Running the programs

`moonlet run` starts one process per device on this computer. Each one reads its own pieces of the inputs, executes its own program, and exchanges values with the others over TCP. No process directs the others: they wait for each other only where the program communicates.

```console
$ moonlet run parts --inputs examples/matmul-2-chips.inputs --results out --record recording
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} ^ → out/y.npy
$ ls out
y.device0.npy
y.device1.npy
y.npy
$ python3 -c "
> import numpy as np
> x, W, y = (np.load(f) for f in ['examples/matmul-2-chips.inputs/x.npy', 'examples/matmul-2-chips.inputs/W.npy', 'out/y.npy'])
> print(y.shape, (y == x @ W).all())"
(8, 16) True
```

- **Inputs and results are NumPy files** (`.npy`, little-endian `f64`, C order). The input folder has one file per loaded value, with the whole value. `y.device1.npy` is what device 1 returned; `y.npy` is put together from all pieces, and copies that should be equal are compared bit by bit.
- **Mistakes are found before anything starts** if possible: files that do not belong together, a missing or wrongly shaped input, an instruction that the backend cannot execute. If a device fails later, the others stop with an error that names it, and no process is left behind.
- **Each device can be started by itself.** `moonlet run` calls the same command that a cluster manager would call, `moonlet run parts --device 1 --join 127.0.0.1:4000 …`. Device 0 listens at that address. With `--timeout <seconds>` (30 if not given) you say how long to wait until all devices are there.

**One device alone.** `--record` stores what every device receives. With that, one device can run again without the others and without a network, and gives the same bits:

```console
$ moonlet run parts --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone
device 1: y → alone/y.device1.npy
$ cmp out/y.device1.npy alone/y.device1.npy && echo same
same
```

### Different kinds of devices (provisional)

A file can hold several programs, each for its own group of devices. In [`examples/prep-2-chips.ir`](examples/prep-2-chips.ir) a CPU computes `x = raw · P`, and the two chips use it:

```
program prep on cpu[0]
  …
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip}  after(prep/cpu:m1)
  …
```

```console
$ moonlet check examples/prep-2-chips.ir
examples/prep-2-chips.ir: 7 instructions, 0 violations, 0 notes
  program prep on cpu[0] sends x (by train/pcie:mv1)
  program train on chip[0..1] sends nothing
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

`split`, `join`, `run` and [`build`](#building-executables) work as before, with one process per device of either kind. `run.plan` then says the kind of each device, `device 2 cpu cpu:0 runs p1`. The inputs of a program are in a folder with its name, `inputs/prep/raw.npy`. To execute one kind with something else than the built-in CPU backend, name a program for it:

```bash
moonlet run parts --inputs inputs --results out --device-program cpu=./my-device
```

Such a program is a crate of its own. It implements `moonlet_runtime::Backend` and its `main` is one line, `moonlet_device::interpret(&MyBackend)`; no crate here has to change. Only programs named with this option are used; nothing is searched for. **This syntax is a first step and may change.** So far a value can only be moved from a program that runs on a single device; [SPEC 1.4 and 3.7](SPEC.md) list what is refused.

The connections are **neither authenticated nor encrypted**, so only loopback addresses are accepted. [SPEC 8.1](SPEC.md) has the details.

### Building executables

Until here, `moonlet run` interprets the programs. `moonlet build` turns each program into Rust source and compiles it. The source is meant to be read: above each piece of code stands its line of the IR, and the computation is written out as loops.

```console
$ moonlet build parts -o built
built: p0
$ sed -n '/chip:m1:/,/^    };/p' built/rust-source/src/p0.rs
    // chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
    let y_p = {
        let (in0, in1) = (&x, &W);
        let (a, b) = (in0.data(), in1.data());
        let mut y = vec![0.0; 128];
        for i_tok in 0..8 {
            for i_hidden in 0..2 {
                for i_ffn in 0..16 {
                    y[i_tok * 16 + i_ffn] += a[i_tok * 2 + i_hidden] * b[i_hidden * 16 + i_ffn];
                }
            }
        }
        Tensor::new(vec![8, 16], y)
    };
$ moonlet run parts --built built --inputs examples/matmul-2-chips.inputs --results out-built
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} ^ → out-built/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **An executable is one device.** It takes the options of `moonlet run --device`, without the folder. The device number is one of them, so devices with the same program share an executable. Built and interpreted devices can take part in the same run.
- **The results have the same bits** as those of the interpreter, because the loops add in the same order.
- **With `--device-program`**, the devices of that kind are the program named there, and all others are executables.
- **An executable knows its system.** If it was built from another one, or for other devices, it stops with an error.
- **Building needs `cargo` and the source of Moonlet**, because Moonlet is not on crates.io. It is looked for where `moonlet` itself was built; `--moonlet <folder>` names another place. Set `CARGO_TARGET_DIR` to keep the compiled libraries, so that later builds are quicker.
- **The same instructions as for the interpreter** can be built. Others are listed before anything is compiled. The programs of all kinds are built, also those of a kind that `--device-program` replaces later, so an instruction that only another backend knows cannot be in the system ([more](#adding-an-instruction)).

## Adding an instruction

The parser, the verifier, `split`, `join`, the cost count and the runtime know instructions only by their answers to a few questions, so a new one needs no change in these crates. Two examples are crates of their own: [`examples/sort-top-k`](examples/sort-top-k) adds `sort` and `top_k`, which every device computes alone, and [`examples/reduce-scatter`](examples/reduce-scatter) adds [a communication instruction](#adding-a-communication-instruction).

An instruction that is computed needs only a definition, which is one line: its operands, its attributes, and what happens to each axis if it is split.

**1. Write the definition into the file.** `whole over` says that the sorted axis must be in one piece; all others, `*`, can be split. Here `hidden` is split, so an `all_gather` comes first ([`sort-split-hidden.ir`](examples/sort-top-k/systems/sort-split-hidden.ir)):

```
op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:5, hidden:8/chip}
  nvswitch:ag1: all_gather x group=chip axis=hidden order=[0 1 2 3] → x.g : {tok:5, hidden:8} ^  after(chip:ld1)
  chip:s1: sort x.g[tok, hidden] over=hidden → y : {tok:5, hidden:8} ^  after(nvswitch:ag1)
  return y
```

This syntax is provisional ([SPEC 1.5](SPEC.md)). `moonlet check` can already check the file. Without a definition, or with a split axis that must be whole, it says so, with the line. An instruction can also have numbers, `n=number` for whole ones and `eps=decimal` for others: `clip x{*} low=decimal high=decimal → {*}`.

**2. Write the computation** and add it to a backend by its name ([`src/lib.rs`](examples/sort-top-k/src/lib.rs), [`src/main.rs`](examples/sort-top-k/src/main.rs)):

```rust
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";

/// The CPU backend, with `sort` and `top_k` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&read(c, x)?, over(c)?)])).expect("a new name");
    …
    all
}
```

```rust
fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
```

**3. Test the definition.** `moonlet_runtime::check_rules` splits every axis of small random inputs, computes the pieces alone, and compares with the undivided result. It pads axes too: padded cells of a result must be 0, which `fill_padding` does. A `sort` that claims `keep over` is found this way ([`tests/values.rs`](examples/sort-top-k/tests/values.rs)). No other tool can notice a wrong definition.

**4. Run it:**

```console
$ moonlet split examples/sort-top-k/systems/sort-split-hidden.ir -o sort-parts
sort-parts: p0.prog run.plan system.ir
$ cargo build -q --manifest-path examples/sort-top-k/Cargo.toml --target-dir sort-target
$ moonlet run sort-parts --inputs examples/sort-top-k/inputs --results sort-out --device-program chip=sort-target/debug/sort-top-k
4 devices, one process each: 1708632 1708634 1708636 1708638
y : {tok:5, hidden:8} ^ → sort-out/y.npy
$ python3 -c "
> import numpy as np
> x, y = np.load('examples/sort-top-k/inputs/x.npy'), np.load('sort-out/y.npy')
> print((y == np.sort(x)).all())"
True
```

A backend that does not have an instruction refuses the program before the run, with a list of what is missing.

- **Executables.** `moonlet build` has only the standard instructions. A program of your own can add functions that write source for others, with `moonlet_codegen::Emitters` and `sources_with`, as the example does.
- **Rules that cannot be written** in an `op` line, for instructions like `lookup` or `pad`, are Rust functions: `OpDef::with_code` and `moonlet::ops::register`. Then every program that reads the file must register them, and the `moonlet` command cannot read it.

#### Adding a communication instruction

`reduce_scatter` gives every device only its own piece of a sum:

```
nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:12/chip, ffn:16}  after(chip:m1)
```

An `op` line cannot say that, so it is a type in Rust that implements three traits ([`src/lib.rs`](examples/reduce-scatter/src/lib.rs)). `Instruction` says what the result must be, `Collective` who takes part, and `Exchange` what the devices send:

```rust
impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax { &self.0 }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> { Kind::Collective(self) }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let digits = partial(inputs[0], op);
        let mut s = t.reduced(State::of(inputs[0]), level)?;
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
        Party::Pieces(partial(inputs[0], op))
    }

    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

impl Exchange for ReduceScatter {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        let (x, axis) = (inputs[0], m.axis(m.op.axis("axis")?)?);
        let mut shape = x.shape().to_vec();
        shape[axis] /= m.call.group.len();
        let mut pieces = vec![];
        if let Some((sum, others)) = net.gather(&m.call, x)?.split_first_mut() {
            for y in others {
                sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
            }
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
- **Communication** goes through `Transport`: `send`, `recv`, `gather`, `scatter`, `all_reduce` and `all_gather`. A transport has to implement only the first two (and `stop`); it can override the others if it has something faster.
- **The `moonlet` command cannot read such a file**, because it does not know the instruction. The error names the line and says what to do. So the tests of the example split the system and start the devices themselves ([`tests/values.rs`](examples/reduce-scatter/tests/values.rs)). They compare four processes with the undivided product, and with `all_reduce` followed by cutting:

```console
$ cargo test -q --manifest-path examples/reduce-scatter/Cargo.toml
```

`load`, `send` and `move` cannot be added to. They are the structure of a program: where values enter, and how they get from one group or program to another.

### Changing a program: same values, and where the time goes

If you or a program changes a system by hand to make it faster, two commands help. Both take system files; nothing has to be split first.

**`moonlet compare`** runs a reference and a changed file with the same inputs and compares the results. Here `ffn` is split instead of `hidden`:

```console
$ moonlet compare examples/matmul-2-chips.ir examples/matmul-2-chips-ffn.ir --random 1
seed 1: same
  largest difference 2.220446049250313e-16 at y[tok 7, ffn 5]: reference -1.8010417515160855, changed -1.8010417515160853; allowed 1.8845053754115683e-10
{"result": "same", "why": null, "value": "y", "largest_difference": 2.220446049250313e-16, "at": {"seed": 1, "cell": {"tok": 7, "ffn": 5}, "reference": -1.8010417515160855, "changed": -1.8010417515160853}, "allowed": 1.8845053754115683e-10, "same_bits": false, "hidden_cells": 0, "first_different": null, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

The exit code is 0 only if the result is the same. A difference may be at most 10⁻¹⁰ of the largest cell of the reference, which leaves room for rounding (`--tolerance` sets another part). [`examples/two-products-wrong.ir`](examples/two-products-wrong.ir) multiplies the wrong one of two values with the same type. All its types are right, so `check` has nothing against it:

```console
$ moonlet check examples/two-products-wrong.ir | tail -1
{"files": 1, "instrs": 9, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 1, "rules": {"RT1": 1}}}
$ moonlet compare examples/two-products.ir examples/two-products-wrong.ir --random 1
seed 1: different
  largest difference 3.5984578321582275 at y[tok 7, c 3]: reference 2.371087853219664, changed -1.2273699789385633; allowed 2.371087853219664e-10
first value of the same name that differs: y, made by chip:m3 in the reference and chip:m3 in the changed file
  largest difference 3.5984578321582275 at y[tok 7, c 3]; allowed 2.371087853219664e-10
  compared by name: 8 values besides the result; the same name is taken to mean the same value
{"result": "different", "why": null, "value": "y", "largest_difference": 3.5984578321582275, "at": {"seed": 1, "cell": {"tok": 7, "c": 3}, "reference": 2.371087853219664, "changed": -1.2273699789385633}, "allowed": 2.371087853219664e-10, "same_bits": false, "hidden_cells": 0, "first_different": {"value": "y", "reference_by": "chip:m3", "changed_by": "chip:m3", "cell": {"tok": 7, "c": 3}, "reference": 2.371087853219664, "changed": -1.2273699789385633}, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

- **Give several seeds,** `--random 1,2,3`, or inputs of your own with `--inputs <folder>`. An input that is the `ids` of a `lookup` gets numbers of rows.
- **What looks equal but proves nothing is not a success:** results that are all 0 or all the same, NaN in both, or no result because the two files have other inputs, axes or sizes. The answer is then `nothing proven` or `not compared`, with the reason, and the exit code is 1.
- **It is a test and not a proof.** It says something about these inputs only.

**`moonlet time`** runs a system 10 times and says how long every instruction takes on every device. The last line is JSON with the same numbers and more; it is left out here:

```console
$ moonlet time examples/matmul-2-chips.ir --random 1 | sed '$d'
These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.
2 devices, 10 runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter

device  instruction                            median  middle half  waiting   own  waits for
0       chip:ld1      load (read file)           16.5    15.3–18.2           16.5
0       chip:ld2      load (read file)            7.6      6.9–7.8            7.6
0       chip:m1       matmul (compute)            1.6      1.3–1.8            1.6
0       nvswitch:ar1  all_reduce (collective)    30.3    23.1–50.1      4.3  22.8  device 1
1       chip:ld1      load (read file)           15.7    14.3–17.6           15.7
1       chip:ld2      load (read file)            7.5      7.5–7.7            7.5
1       chip:m1       matmul (compute)            1.7      1.3–1.9            1.7
1       nvswitch:ar1  all_reduce (collective)    30.2    27.3–35.5      0.0  30.2

device   all  files  compute  waiting  moving  rest   memory  values
0       60.1   24.1      1.6      4.3    22.8   7.4  4.2 MiB  2.0 KiB at nvswitch:ar1
1       56.1   23.2      1.7      0.0    30.2   1.0  4.3 MiB  2.0 KiB at nvswitch:ar1
memory: the most that the process had, with the program itself; values: the most that the values of the program need at once

longest without waiting and files: nvswitch:ar1 on device 1, 30.2 µs
a whole run: 70.6 µs (57.6–85.4)
  without clocks at the lines: 82.7 µs (69.6–89.3); reading the clocks takes at most 0.1 µs per device
not in it: 3214.1 µs to start the processes, to check the programs, and to connect
```

`own` is the time without waiting: computing, or moving data. In a pipeline, `waits for` leads to the device that holds up the others.

**These are times of the CPU and the loopback network of one computer.** On real hardware the proportions are different, so they do not tell which placement is better there. [SPEC 8.3 and 8.4](SPEC.md) define the tolerance, waiting, and the JSON.

## Writing models in Python

The package in [`crates/frontend/python`](crates/frontend/python/README.md) reads a model written as Python functions and writes the logical file that `moonlet logical` checks.

## Using the library

```toml
[dependencies]
moonlet = { path = "<this folder>/crates/moonlet" }
```

This is [`crates/moonlet/examples/inspect.rs`](crates/moonlet/examples/inspect.rs):

```rust
//! Reads a system IR file, checks it, and prints what each binary does.
//!
//! ```text
//! cargo run -p moonlet --example inspect -- examples/matmul-2-chips.ir
//! ```

use moonlet::System;
use moonlet::verify::verify_system;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect <system file>")?;
    let text = std::fs::read_to_string(&path)?;

    let system = System::parse(&path, &text)?;
    assert_eq!(System::parse(&path, &system.to_string())?, system); // what is printed reads back as the same

    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = verify_system(&system)?;
    for v in &report.violations {
        println!("violation {v}");
    }
    println!("returns {}, {} violations", system.returns, report.violations.len());
    Ok(())
}
```

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.ir
chip: load makes x : {tok:8, hidden:4/chip}
chip: load makes W : {hidden:4/chip, ffn:16}
chip: matmul makes y.p : {tok:8, ffn:16} +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} ^
returns y, 0 violations
```

To generate IR, build the types and print them; `System::new` puts the instructions in canonical order. `verify::transfer` gives the output state of an instruction from the types of its inputs. `cargo doc --open` shows the full API.

## Crates

```
crates/
  moonlet/    the IR: types, parser, printer, topology, verifier
  frontend/   writing a model, and reading it
    logical/  reads, checks and flattens logical files
    python/   the Python package, which writes logical files
  compiler/   making the programs of the devices
    compile/  model, topology and placement → system
    split/    system → one program for each device
    cost/     facts per instruction, estimated times
  runtime/    the process of a device
    runtime/  runs one device program; interfaces Backend and Transport
    device/   everything around the program: options, meeting, results
    tcp/      a transport: TCP on one computer
  backend/    computing on one kind of device
    cpu/      a backend: all compute instructions, as plain loops
    codegen/  device programs → Rust source and executables
  tools/      the command-line tools
```

The package in `crates/backend/cpu` is `moonlet-cpu`, and so on; that of `crates/tools` is `moonlet-tools`. The folders around them are not crates: they only say what belongs together.

`moonlet` and `moonlet-logical` know nothing about the others or each other: `moonlet-compile` joins them. `moonlet-split` needs only `moonlet`, and `moonlet-runtime` needs both. `moonlet-cpu` and `moonlet-tcp` implement its interfaces, so another backend or transport can take their place. Generated source depends only on `moonlet-device`, and a program for another kind of device needs it too. Nothing should depend on `moonlet-tools`.

To add a crate:

1. Create `crates/<group>/<name>/` and call the package `moonlet-<name>`. The workspace includes everything in the four groups.
2. In its `Cargo.toml`, take the shared fields (`version.workspace = true`, and the same for `edition`, `rust-version`, `license` and `publish`) and depend on the core with `moonlet.workspace = true`.
3. Copy `LICENSE` into it, so that a packaged crate contains it.

A new kind of device is a crate that implements `moonlet_runtime::Backend`, used with `--device-program` ([above](#different-kinds-of-devices-provisional)). A new way to communicate is one that implements `moonlet_runtime::Transport`; the command-line tool always uses `moonlet-tcp`, and there is no option to choose yet. A new instruction needs no crate in here ([above](#adding-an-instruction)).

Possible future crates are more backends and transports, or a bridge to MLIR. None of them exists.

## Status and limits

This is an early version.

- **The format may change** in any release. In particular, the line `split chip = chip⟨4⟩ × chip⟨2⟩`, for using one level as several digits, is a provisional proposal ([SPEC 1.3](SPEC.md)), several programs in one file ([SPEC 1.4](SPEC.md)) and `op` lines ([SPEC 1.5](SPEC.md)) are provisional first steps, and 12 questions are open ([SPEC 6](SPEC.md)).
- **Running is a first step.** `moonlet run` and `moonlet build` work on one computer, on the CPU. They know all compute instructions ([what they compute](SPEC.md#33-compute-instructions-input-state--output-state)), but no `rename` with a range condition, and `all_reduce`, `all_gather`, `send` and `move`. Only small programs have been run, such as products, pipelines and a normalisation, on up to 18 devices; a transformer has not.
- **Nothing is optimised.** The loops are plain, a collective goes through one device, and work does not overlap. For two devices that multiply 1024 × 1024 matrices, five runs of each took 547–571 ms interpreted and 145–164 ms built. This is a rough figure, with process start and files included, from a computer that was busy with other work.
- **There is no backend for real hardware**, and executables are for the CPU too. Elements are always `f64`, because the IR does not say what an element is.
- **A device that hangs without ending is not noticed.** The others wait for it, as they would for a long computation.
- **The program that generates this IR is not included**, so for now IR is written by hand or by your own code.
- **The verifier checks consistency, not intent.** It does not notice `mul` where `add` was meant, because the types are the same ([SPEC 4](SPEC.md)). `moonlet compare` can, if there is a right version to compare with and the backend can run both.
- **Measured times are those of one CPU,** with processes instead of chips and loopback instead of links. Executables and other device programs are not timed yet.
- **Estimated times have never been compared with measurements.** `moonlet-cost` does not read files with named programs.
- The instruction set covers what was needed for transformer inference: 18 core instructions, and `move` between programs. More [can be added](#adding-an-instruction), also for communication, but the `moonlet` command reads only those that an `op` line can define. Cache updates, several return values and mixture-of-experts routing are missing.

## Licence

Copyright The Moonlet Authors. Licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE).
