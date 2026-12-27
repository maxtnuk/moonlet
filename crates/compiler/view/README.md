# moonlet-view

Writes a plan, or a recording of a run in PyTorch, as one page for a browser: which device has which piece of every value, and when it does what. The page is a file by itself and asks for nothing from outside.

```console
$ moonlet show examples/matmul-2-chips.system.moonlet --html plan.html
plan.html: open it in a browser
```

- What is on the page: [See a plan in a browser](../../../docs/plan/page.md).
- Several plans on one page: [Compare placements](../../../docs/plan/compare.md).
- A run without a plan: [Draw what your PyTorch code did](../../../docs/pytorch/page.md).
- To call it from Rust, or to change the page: [`lib.rs`](src/lib.rs), or `cargo doc -p moonlet-view --open`.
