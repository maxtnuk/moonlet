# Format of a recording

A recording is the folder that [`moonlet.torch.Recorder`](record.md) writes. A [recording of `moonlet run`](../running/devices.md#a-recording-of-moonlet-run) is something else: what the devices of a plan received.

One rank of a program that adds up a matrix product wrote this:

<!-- run: cat examples/followed/right/rank0.rec -->
```console
moonlet recording 1
torch 2.16.0+cu132
rank 0 of 2
input x %0:float64[8,2]&0 at [0,0]
input W %1:float64[2,16]&1 at [0,0]
aten::mm(self=%0, mat2=%1) -> %2:float64[8,16]&2 @ matmul.py:24
begin 0 c10d::allreduce_(tensors=[%2], process_group=?ProcessGroup, reduce_op=?ReduceOp, sparse_indices=none, async_op=false, timeout=-1, config=none) group 0 [0,1] reduce sum @ matmul.py:25
began 0 -> [[%2], ?Work]
waited 0
result %2 @ matmul.py:28
finished
```

Each rank writes `rank<k>.rec`, a line for each thing that happens, and at once, so that a rank that hangs has a file too:

| Line | Meaning |
|---|---|
| `moonlet recording 1`, `torch <version>`, `rank 0 of 2` | the head |
| `input x %0:float64[8,2]&0 at [0,2]` | this tensor is the piece of `x` that begins at this cell. `at` and `axes tok,hidden` can be missing. After `at`, `of [16,4]` is the shape of the whole tensor, if the program says it (`whole=`) or PyTorch divided it (`DTensor`). A piece with [padding](padding.md) has `at` without it |
| `aten::mm(self=%0, mat2=%1) -> %2:float64[8,16]&2 @ f.py:9` | an operation, its arguments and what it made; `!%2` is an argument that it writes to |
| `aten::lift_fresh(self=%3:float32[]&3, value=0.5) -> %3 @ f.py:9` | `torch.tensor(0.5)`. The number is written if the tensor has one cell and is on the CPU |
| `begin 0 c10d::allreduce_(…) group 0 [0,1] reduce sum @ f.py:10` | a collective starts: its number, the name of the group, its ranks in order. ` strides %2=[6,1]` before the `@` is for tensors that are not contiguous |
| `began 0 -> …`, `waited 0`, `asked 0 is_completed` | the call came back; `wait()` came back; the program asked in another way |
| `op rule f model.py:3 [tok, h]` | in the head: the function `f` stands for the instruction `rule`. The axes are there if the program says them |
| `call 0 op::rule(q=%1, n=64) @ f.py:9`, `called 0 -> [%4]` | the function is called, and what it returned, or `called 0 raised`. The lines in between are its inside |
| `in layers.0.attn`, `out layers.0.attn` | a module of the model begins, and ends or raises an error. Only `Recorder(folder, model)` writes this. A module that is called again, or by `checkpoint` in the backward pass, has these lines again |
| `result %2 @ matmul.py:28` | the result, and the line that says so |
| `finished`, `stopped <error>` | the end; without it, the process was killed |

`%2` is a tensor. After it come its element type, its shape and the number of its memory, where they are new. The `Recorder` keeps no tensor alive, except those of a collective until `wait()`.

**Not in the recording:** operations of other threads, what a compiled function does inside, and what other libraries write to the memory of a tensor. After `numpy()` or `data_ptr()` while the `Recorder` is open, nothing is assumed about that memory.
