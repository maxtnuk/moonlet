# Run a plan from its files

`moonlet run` does what [`plan.start`](../running.md) does, with files for the inputs and the results. It also takes a plan that was [changed by hand](../plan/change.md). Here `plan.system.moonlet` is [that of Getting started](plan.md), and the folder `inputs` has `x.npy`, `up.npy` and `down.npy`, as `np.save` writes them:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
python files.py && cd mlp
mkdir inputs
python3 -c "
import numpy as np
cells = np.random.default_rng(1)
for name, shape in {'x': (8, 4), 'up': (4, 16), 'down': (16, 4)}.items():
    np.save(f'inputs/{name}.npy', cells.normal(size=shape).astype(np.float32))"
-->
```console
$ moonlet run plan.system.moonlet --inputs inputs --results out
2 devices, one process each: 1956473 1956475
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
$ ls out
mlp.device0.npy
mlp.device1.npy
mlp.npy
```

- **Inputs** are NumPy files, one for each input of the model, with its name. A file always has the whole value: each device takes its piece from it.
- **The axes of a file** are in the order of the model. The numbers have the type of the plan, here `f32`, and nothing is rounded.
- **Results** are in `out`, which must not be there before. `mlp.npy` is the whole result, and `mlp.device1.npy` what device 1 returned.

A missing file or a wrong shape is found before anything starts. `--random 1` makes inputs by itself.

[`moonlet run`](../commands/run.md) has all options, and [More ways to run](../advanced/running.md) what else can be done with a plan.
