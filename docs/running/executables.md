# Build executables

`moonlet run` interprets the programs. `moonlet build` turns each program into Rust source and compiles it. The source is meant to be read: above each piece of code stands its line of the plan, and the computation is written out as loops.

```console
$ moonlet build examples/matmul-2-chips.system.moonlet -o built
built: p0
$ sed -n '/chip:m1:/,/^$/p; /^fn matmul_1/,/^}/p' built/rust-source/src/p0.rs
    // chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
    v.y_p.set(matmul_1(&v.x, &v.W));
    v.W.clear();
    v.x.clear();

fn matmul_1(in0: &Tensor, in1: &Tensor) -> Tensor {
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
}
$ moonlet run examples/matmul-2-chips.system.moonlet --built built --inputs examples/matmul-2-chips.inputs --results out-built --record recording
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out-built/y.npy
$ moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **An executable is one device.** It takes the options of `moonlet run --device`, without the folder. The device number is one of them, so devices with the same program share an executable. Built and interpreted devices can take part in the same run.
- **Instructions that compute the same share a function**, such as those of the layers of a model. So a build takes time in proportion to the number of layers.
- **The results have the same bits** as those of the interpreter, because the loops add in the same order.
- **An axis with an upper bound** is a variable in the source, `size_tok`, and one of its 8 pieces has `part_tok_8` entries. The executable finds the size in the inputs when it starts, so it is built once for all sizes.
- **An executable knows its system.** If it was built from another one, or for other devices, it stops with an error.
- **Building needs `cargo` and the source of Moonlet**, because Moonlet is not on crates.io. It is looked for where `moonlet` itself was built; `--moonlet <folder>` names another place. Set `CARGO_TARGET_DIR` to keep the compiled libraries, so that later builds are quicker.
- **The same instructions as for the interpreter** can be built. Others are listed before anything is compiled.

[`moonlet build`](../commands/build.md) has all options.
