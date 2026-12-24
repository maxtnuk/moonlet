# Comparing

You changed an IR file, by hand or with a program, to make it faster. Does it still compute the same, and what takes the time? The commands here take IR files; nothing has to be split first.

## Are the values the same?

`moonlet compare` runs a reference and a changed file with the same inputs and compares the results. Here `ffn` is split instead of `hidden`:

```console
$ moonlet compare examples/matmul-2-chips.system.moonlet examples/matmul-2-chips-ffn.system.moonlet --random 1
seed 1: same
  largest difference 2.220446049250313e-16 at y[tok 7, ffn 5]: reference -1.8010417515160855, changed -1.8010417515160853; allowed 1.8845053754115683e-10
{"result": "same", "why": null, "value": "y", "largest_difference": 2.220446049250313e-16, "at": {"seed": 1, "cell": {"tok": 7, "ffn": 5}, "reference": -1.8010417515160855, "changed": -1.8010417515160853}, "allowed": 1.8845053754115683e-10, "same_bits": false, "hidden_cells": 0, "first_different": null, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

The last line has the same as JSON. The exit code is 0 only if the result is the same. A difference may be at most 10⁻¹⁰ of the largest cell of the reference, which leaves room for rounding (`--tolerance` sets another part). It is more if something is computed in a type with fewer digits, such as `bf16`.

[`two-products-wrong.system.moonlet`](../examples/two-products-wrong.system.moonlet) multiplies the wrong one of two values with the same type. All its types are right, so `check` finds no violation. `compare` does find it, and names the first value that differs:

```console
$ moonlet check examples/two-products-wrong.system.moonlet | sed '$d'
examples/two-products-wrong.system.moonlet: 9 instructions, 0 violations, 1 notes
  note RT1  nvswitch:ar1 (line 11): u is neither read nor returned (SPEC 6.2)
$ moonlet compare examples/two-products.system.moonlet examples/two-products-wrong.system.moonlet --random 1 | sed '$d'
seed 1: different
  largest difference 3.5984578321582275 at y[tok 7, c 3]: reference 2.371087853219664, changed -1.2273699789385633; allowed 2.371087853219664e-10
first value of the same name that differs: y, made by chip:m3 in the reference and chip:m3 in the changed file
  largest difference 3.5984578321582275 at y[tok 7, c 3]; allowed 2.371087853219664e-10
  compared by name: 8 values besides the result; the same name is taken to mean the same value
```

[Mistakes that people reported](../examples/reported-bugs/README.md) in other projects, written as small files: some are found by `check`, one only by `compare`, and one by neither.

- **Give several seeds,** `--random 1,2,3`, or inputs of your own with `--inputs <folder>`. An input that is the `ids` of a `lookup` gets numbers of rows.
- **What looks equal but proves nothing is not a success:** results that are all 0 or all the same, NaN in both, or no result because the two files have other inputs, axes or sizes. The answer is then `nothing proven` or `not compared`, with the reason, and the exit code is 1.
- **It is a test and not a proof.** It says something about these inputs only.

The [tools reference](tools-reference.md#comparing-two-systems) defines the tolerance and the JSON.

## Does it compute what the model says?

If there is a model, `moonlet same` needs no reference and no inputs. It runs nothing, so it also works for a model that is too large to run here. It leaves out what only moves pieces, writes out what is left as expressions over the inputs, and compares them with those of the model that the placement names:

```console
$ moonlet same examples/two-products.place.moonlet examples/two-products.system.moonlet
same
$ moonlet same examples/two-products.place.moonlet examples/two-products-wrong.system.moonlet
different
examples/two-products.logical.moonlet:6:12: chip:m3: matmul v[tok, b], W[b, c] contract=b is not product of the model: it reads v here and u in the model
  | return u *[b] W
  |          ^
```

- **The system can be divided in another way** than the placement says. Only the model and its function are taken from there. A result can stay in pieces: the answer is `same` if they are together the value of the model, and a line below says so.
- **`different`** comes with the first line that computes something that the model does not, and with its place in the model. Also a result that has its axes in another order is different.
- **`unclear`** means that nothing can be said, with the reason. The exit code is 0 only for `same`.
- **It does not see** a mistake in reading the model, a kernel that computes something else than its instruction says, or rounding. An expression that is equal only by a law of arithmetic, such as (a + b) + c and a + (b + c), is `different`.

### Several instructions in one

An `op` line ([SPEC 1.5](../SPEC.md#15-instructions-that-a-file-defines-provisional)) says what an instruction does with axes, and not what it computes. In [`two-products-in-one.system.moonlet`](../examples/two-products-in-one.system.moonlet), `chain` does the work of two `matmul`:

```console
$ moonlet same examples/two-products.place.moonlet examples/two-products-in-one.system.moonlet
unclear
examples/two-products-in-one.system.moonlet: chip:c1: nothing says what chain computes. The model does not have it
  help: if its result has the name of a value of the model, --assume chain takes it for that value and compares the rest
$ moonlet same examples/two-products.place.moonlet examples/two-products-in-one.system.moonlet --assume chain
same, if this is what these instructions compute, which was not checked:

chain at chip:c1
  chain(x, V, W):
    return x *[a] V *[b] W
```

`--assume` takes the result of the instruction for the value of the model that has the same name, here the one that is returned. The rest is compared, and the function is what the model computes from the operands to there. **Compare it with your kernel**: nothing else does. `--assume` can be given several times.

If the model needs something for this value that the instruction does not read, the answer is `different`. It is `unclear` if the same instruction would have to compute two things, for example because `k` and `v` are exchanged in one layer.

## Did a PyTorch program do what the IR says?

A program that somebody wrote for `torch.distributed` can be followed. [`examples/followed/matmul.py`](../examples/followed/matmul.py) says which tensors are the inputs, where their pieces begin, and which one is the result:

```python
with Log(sys.argv[1]) as log:
    log.input("x", x, start=[0, 2 * rank])
    log.input("W", W, start=[2 * rank, 0])
    y = x @ W
    dist.all_reduce(y)
    if sys.argv[1] == "twice":
        dist.all_reduce(y)
    log.result(y)
```

Every rank writes a log, on any backend of PyTorch. `moonlet follow` compares the logs with the IR file, and needs no PyTorch:

```console
$ moonlet follow examples/matmul-2-chips.system.moonlet examples/followed/right
matches, if the inputs have the cells that the run says
$ moonlet follow examples/matmul-2-chips.system.moonlet examples/followed/twice
different
  rank 0 1, matmul.py:27: all_reduce of y, which every rank has whole, so it is counted 2 times
```

Names and starts need not be written by hand. A module has names for its weights, and `forward` has names for its arguments:

```python
with Log("logs", model, names={"layers.{layer}.mlp.up_proj.weight": "layers_mlp_up"}):
    y = model(x)
```

What the run reads is an input, and what `forward` returns is the result. `names` is only for what the IR calls something else; `{layer}` is any number. For a function, `y = log.call(f, x, W)` does the same. Names that have no partner are listed, those of the run and those of the IR.

- **`different`** comes with the ranks and the line of the Python file. It means that a rank does something that the IR does not say: another value, piece, group or reduction, a result used before `wait()`, or ranks that wait for each other. The numbers can be right by chance.
- **`looks equal`** means that something in the log is not understood, such as an operation that `moonlet follow` does not know, and the results still have the same cells for a few random inputs. That is no proof: a very small eps would not show.
- **`unclear`** means that nothing can be said, with the reason. The exit code is 0 only for `matches`, also if it comes with a condition.
- **`start` can be left out.** Then the piece is taken for the one that the IR gives this device, and the answer says that this is a condition: `matches, if the inputs have the cells that the system says`. The exit code is 0 then too, also if a rank has cut the wrong piece. `--inputs` compares the cells, so give it wherever only the exit code is looked at, as in CI.
- **It does not see** a kernel that computes something wrong, because the log has names, shapes, the numbers in the program and the order of what happened, and no cells of inputs and weights. With `Log(…, cells=True)` and `--inputs <folder>`, the cells of the inputs are compared too, which finds weights that were cut or rounded in another way.

[This list](../crates/compiler/follow/README.md) has the operations that it knows. It works with PyTorch 2.14 to 2.16. The [tools reference](tools-reference.md#following-a-run) describes the log. [The MLP of a Llama layer](../examples/llama-mlp/README.md) goes the whole way, from a module for one device to its log.

## Where the time goes

`moonlet time` runs a system 10 times and says how long every instruction takes on every device. The last line is JSON with the same numbers and more; it is left out here:

```console
$ moonlet time examples/matmul-2-chips.system.moonlet --random 1 | sed '$d'
These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.
2 devices, 10 runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter

device  instruction                            median  middle half  waiting   own  waits for
0       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
0       chip:ld2      load (read file)            5.1      5.0–5.1            5.1
0       chip:m1       matmul (compute)            2.5      2.3–2.7            2.5
0       nvswitch:ar1  all_reduce (collective)    19.1    18.3–21.5      3.3  15.6  device 1
1       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
1       chip:ld2      load (read file)            5.1      5.0–5.7            5.1
1       chip:m1       matmul (compute)            2.7      2.3–3.1            2.7
1       nvswitch:ar1  all_reduce (collective)    19.9    18.4–21.7      0.0  19.9

device   all  files  compute  waiting  moving  rest   memory  values
0       39.1   15.5      2.5      3.3    15.6   2.1  4.7 MiB  2.0 KiB at nvswitch:ar1
1       39.7   15.5      2.7      0.0    19.9   1.6  4.8 MiB  2.0 KiB at nvswitch:ar1
memory: the most that the process had, with the program itself; values: the most that the values of the program need at once

longest without waiting and files: nvswitch:ar1 on device 1, 19.9 µs
a whole run: 42.5 µs (41.7–44.4)
  without clocks at the lines: 48.0 µs (40.6–53.5); reading the clocks takes at most 0.1 µs per device
not in it: 2987.5 µs to start the processes, to check the programs, and to connect
```

`own` is the time without waiting: computing, or moving data. In a pipeline, `waits for` leads to the device that holds up the others.

**These are times of the CPU and the loopback network of one computer.** On real hardware the proportions are different, so they do not tell which placement is better there. The [tools reference](tools-reference.md#times) defines waiting and the JSON.

To estimate times for other hardware from the bytes and multiplications of each instruction, see [`moonlet-cost`](../crates/compiler/cost/README.md).
