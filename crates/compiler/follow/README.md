# moonlet-follow

Says whether a run in PyTorch did what a plan says. `moonlet.torch.Recorder` writes a recording of the run, with one file for each rank, and this crate compares it with the plan. It needs no PyTorch.

Here both ranks add up `y` twice:

```console
$ moonlet follow examples/matmul-2-chips.system.moonlet examples/followed/twice
different
  rank 0 1, matmul.py:27: `all_reduce` of `y`, which every rank has whole, so it is counted 2 times
```

- To check your own program: [Check a PyTorch layer, step by step](../../../docs/pytorch.md).
- What the answers prove, and what they miss: [What an answer proves](../../../docs/pytorch/proof.md).
- How often it is right: [Does it find mistakes?](../../../docs/benchmarks/mistakes.md).
- Which operations it knows: [PyTorch operations that are known](../../../docs/pytorch/known.md).
- To call it from Rust: the example in [`lib.rs`](src/lib.rs), or `cargo doc -p moonlet-follow --open`.
