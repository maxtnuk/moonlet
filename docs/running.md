# Run a plan

`moonlet run` runs a plan on this computer. It starts one process per device. Each one reads its own pieces of the inputs, executes its own program, and exchanges values with the others over TCP:

```console
$ moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} f64 ^ → out/y.npy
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

This is for finding out whether a plan is right. It is not a fast way to run a model.

- **Inputs and results are NumPy files** (`.npy`, little-endian, C order). The input folder has one file per loaded value, with the whole value. Its numbers must be ones that the [element type](../SPEC.md#38-element-types) of the value has: for `bf16`, they are rounded before they are saved. NumPy itself computes in `f64`, so for an `f32` value save `x.astype(np.float32)`. `y.device1.npy` is what device 1 returned. `y.npy` is put together from all pieces, and copies that should be equal are compared bit by bit. With `return y, z` there are such files for each of the two.
- **An axis can have an upper bound**, `dim tok: ..4096` in the model. Then the same program runs with inputs of any size from 1 to 4096. Every device reads the size from the heads of the input files, so it needs those files. All inputs with the axis must agree, and devices that found different sizes do not start together.
- **Mistakes are found before anything starts** if possible: files that do not belong together, a missing or wrongly shaped input, an instruction that the backend cannot execute. If a device fails later, the others stop with an error that names it, and no process is left behind.

No process directs the others: they wait for each other only where the program communicates. [Start the devices one by one](running/devices.md) says how they meet.

## Go on

| You want to | Read |
|---|---|
| see what one device has to do | [Make one program for each device](running/split.md) |
| look at one device without the others | [Run one device alone](running/alone.md) |
| have a program that you can read, and start by itself | [Build executables](running/executables.md) |
| know what takes the time | [Measure the times](running/times.md) |
| use another program for some of the devices | [Use different kinds of devices](running/kinds.md) |
| run a plan with several memories, or a loop over pieces | [Memories and loops on the CPU](running/memories.md) |
| know every option | [`moonlet run`](commands/run.md) |
