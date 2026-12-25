# Contributing

Bugs, questions and small fixes are welcome. For a new instruction, a change of the text format or of what a line means, please open an issue first: these are decided before the code. An instruction of your own [needs no change here](docs/extending.md).

## Build and test

You need [Rust](https://rustup.rs), Python 3.14 and [nextest](https://nexte.st).

```bash
cargo build                                        # everything in Rust
cargo nextest run -p moonlet-follow broadcast      # the tests of one crate with this word in their name
cd crates/frontend/python
pip install . --group dev && python -m pytest      # the Python package
```

Install the Python package again after every change; with `pip install -e .`, only after changes in Rust. If you change what is said about a mistake in a model, `pytest --write` writes the comments in its tests again.

The tests that record a program are left out without PyTorch 2.14 to 2.16. Run the tests of what you changed; all of them take long.

The commands in the documents are tests too. `BLESS=1 cargo nextest run -p moonlet-tools --test docs` writes what they print now; read the difference before you commit it.

## Lint

No warnings are left:

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
cd crates/frontend/python && ruff check && ruff format --check && ty check
```

Do not run `cargo fmt`. The Rust code is not in its form, and the change would be lost among the others.

## Pull requests

- **One decision in each.**
- **The five sections of the [template](.github/pull_request_template.md):** What, Why, Paths not taken, Checked, Limits. Each has less than 400 characters. Longer reasoning goes into a document.
- **Checked** also says what you did not run.
- **A test that fails without your change.** If the change decides an answer, such as `matches`, add a program that is wrong and one that is right.
- The checks on GitHub start when a maintainer puts the label `run-ci` on the pull request.

## What can change

Before 1.0, everything: the text format, the Python names, the logs and the answers. The [changelog](CHANGELOG.md) says what did. Nothing is kept only for older versions.

Contributions are under the [Apache License 2.0](LICENSE), like the rest.
