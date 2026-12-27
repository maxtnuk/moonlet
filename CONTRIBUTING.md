# Contributing

Bugs, questions and small fixes are welcome. For a new instruction, a change of the text format or of what a line means, please open an issue first: these are decided before the code. An instruction of your own [needs no change here](docs/extending.md).

## Build and test

You need [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and [nextest](https://nexte.st). First, in the folder of the repository, `uv sync --group torch && source .venv/bin/activate`: the tests of the documents need the package too.

```bash
cargo build                                        # everything in Rust
cargo nextest run -p moonlet-follow broadcast      # the tests of one crate with this word in their name
cd crates/frontend/python && pytest                # the Python package
```

After a change in Rust, write `uv sync --group torch` again before the tests of the Python package. A change in Python needs nothing. What is installed is in `uv.lock`; `uv lock --upgrade` makes it newer. If you change what is said about a mistake in a model, `pytest --write` writes the comments in its tests again.

Without `--group torch`, the tests that record a program are left out. Run the tests of what you changed; all of them take long.

The commands in the documents are tests too. `BLESS=1 cargo nextest run -p moonlet-tools --test docs` writes what they print now; read the difference before you commit it.

A page can be read without a terminal: code, then what it prints or a picture, then what that means. So most commands are in a comment, which GitHub and the book do not show, right before the block with the output:

````markdown
<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/one_chip.py .
python one_chip.py
-->
```console
True
```
````

A comment without such a block is for commands that print nothing, as those that make a page. Commands are shown, with `$ `, only where they are what the page is about. For readers who want to run the file, the last line of a page can be ``Try it: `python a.py`, [the whole file](a.py)``.

## Lint

No warnings are left:

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
cd crates/frontend/python && ruff check && ruff format --check && ty check
```

Do not run `cargo fmt`. The Rust code is not in its form, and the change would be lost among the others.

In Rust, a text of four or more lines, such as a program, is written as in a file: `r#"…"#`, not joined with `\n` or `concat!`. It begins right after the quote, so no line is added, and its lines are not indented with the code. In a list of `#[test_case]`, a short one stays in its line.

## Pull requests

- **One decision in each.**
- **The five sections of the [template](.github/pull_request_template.md):** What, Why, Paths not taken, Checked, Limits. Each has less than 400 characters. Longer reasoning goes into a document.
- **Checked** also says what you did not run.
- **A test that fails without your change.** If the change decides an answer, such as `matches`, add a program that is wrong and one that is right.
- The checks on GitHub start when a maintainer puts the label `run-ci` on the pull request. If somebody else puts it on, no test runs.

## Crates of Moonlet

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
    view/     a plan, or a recording of a run, as a page for a browser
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

## Build wheels of the Python package

A wheel has the Rust part already compiled, so who installs it needs no Rust. This makes them for Linux, with the source archive, in `crates/frontend/python/dist/`:

```bash
uv run --only-group wheels crates/frontend/python/build_wheels.sh
uv pip install crates/frontend/python/dist/moonlet-*_x86_64.whl
```

- **What it needs:** `rustup`, and an x86_64 computer with Linux. That makes both wheels, for x86_64 and aarch64. No container is needed: [zig](https://ziglang.org), which comes with the group `wheels`, links for an older Linux than the one it runs on.
- **The same commit gives the same files** in any folder.
- **Where they install:** where glibc is 2.28 or newer (`manylinux_2_28`), such as Debian 10, Ubuntu 20.04, RHEL 8 and later. The wheels of PyTorch ask for the same.
- **Not for Alpine** (musl), because PyTorch has no wheels for it either. The source archive is not tried there.
- **The command `moonlet`** is not in a wheel. [Install Moonlet](docs/install.md#the-command-moonlet) says how to get it.

The workflow [`wheels.yml`](.github/workflows/wheels.yml) runs the same script. Nothing publishes the wheels.

## What can change

Before 1.0, everything: the text format, the Python names, the recordings and the answers. The [changelog](CHANGELOG.md) says what did. Nothing is kept only for older versions.

Contributions are under the [Apache License 2.0](LICENSE), like the rest.
