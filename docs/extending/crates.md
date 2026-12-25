# Crates of Moonlet

```text
crates/
  moonlet/    the IR: types, parser, printer, topology, verifier
  frontend/   writing a model, and reading it
    logical/  reads, checks and flattens logical files
    python/   the Python package, which writes logical files
  compiler/   making the programs of the devices
    compile/  model, topology and placement → plan
    same/     does a plan compute what its model says?
    follow/   did a PyTorch program do what a plan says?
    split/    plan → one program for each device
    cost/     facts per instruction, estimated times
    view/     a plan, or the logs of a run, as a page for a browser
  runtime/    the process of a device
    runtime/  runs one device program; interfaces Backend, Device and Transport
    device/   everything around the program: options, meeting, results
    tcp/      a transport: TCP on one computer
  backend/    computing on one kind of device
    cpu/      a backend: all compute instructions, as plain loops
    codegen/  device programs → Rust source and executables
  tools/      the command `moonlet`
  utils/      small helpers that several crates share
```

The package in `crates/backend/cpu` is `moonlet-cpu`, and so on.

- `moonlet` knows nothing about the others, and nothing should depend on `moonlet-tools`.
- `moonlet-same` does not need the compiler, whose mistakes it finds.
- `moonlet-cpu` and `moonlet-tcp` implement interfaces of `moonlet-runtime`, so another backend or transport can take their place.
- Generated source, and a program for another kind of device, need only `moonlet-device`.
- `moonlet-utils` depends on nothing, and does not know what a program is.

To add a crate:

1. Create `crates/<group>/<name>/` and call the package `moonlet-<name>`. The workspace includes everything in the four groups.
2. In its `Cargo.toml`, take the shared fields (`version.workspace = true`, and the same for `edition`, `rust-version`, `license` and `publish`) and depend on the core with `moonlet.workspace = true`.
3. Copy `LICENSE` into it, so that a packaged crate contains it. Give it a short `README.md`: what it is in one sentence, the shortest example, and where to read more.

The libraries from outside are `winnow` for the parsers, `smol_str` for short names, `rayon` for the threads of the compiler, and `pyo3` for the Python package.

Before a change goes in, all tests have to pass:

```bash
cargo nextest run --workspace  # https://nexte.st; or: cargo test --workspace
```
