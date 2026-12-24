# Measured times

A log has the order of the operations and no times, because writing it takes time itself. Run the program once more without the log, with `torch.profiler`, and put its file next to the logs:

```text
from torch.profiler import ProfilerActivity, profile

with torch.no_grad():
    for _ in range(100):                    # as many as take 2 seconds
        model(x)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        dist.barrier()                      # all ranks begin together
        model(x)
        torch.cuda.synchronize()            # only on a GPU
    p.export_chrome_trace(f"my-run/rank{rank}.trace.json")

    with Log("my-run", model):
        model(x)
```

The folder `my-run` has to be there, with `rank0.trace.json` for rank 0 and so on. Without a GPU, leave out `ProfilerActivity.CUDA`.

**Do not measure the first calls.** A GPU that had nothing to do runs slowly at first: after 3 calls, a product of two matrices took 2.1 and 5.4 ms, and after 2 seconds 0.17 to 0.2 ms. Give the number of calls and not a time, since all ranks have to make as many.

Then draw the page as always:

```text
moonlet show my-run --html run.html
```

If there are such files, the page has their times. "Times" above it goes back to the order.

## Is the communication hidden behind computing?

A table below the times says it for each rank:

```text
rank    computes  communicates  of that, while it computes  neither
rank 0  32.47 ms       5.96 ms                2.58 ms, 43 %  3.60 ms
rank 1  29.65 ms      12.22 ms                5.61 ms, 46 %  3.19 ms
```

Rank 0 communicates for 5.96 ms, and computes during 2.58 ms of them. In the rest it computes nothing, which the page draws with stripes. That is not always waiting: the time between two operations is also that of Python. `neither` counts from the first operation of all ranks to the end of the last one, so a rank that begins late has more of it.

| On | A bar goes |
|---|---|
| a CPU | from the call of an operation to its return |
| a GPU | from the begin of its first kernel to the end of its last one. An operation without a kernel, such as `view`, has no bar |
| the network | from the call to the end of the exchange. If a GPU has the tensor: from the first copy to the last one |

Closing a module does not change the table. The bar of a closed module also covers the time between its operations, and the table does not count that.

## If the file does not fit

Every operation of the log must be in the file, in the same order and with the same shapes. Otherwise there is no page, and the first line that differs is named:

```text,wrap
my-run/rank0.trace.json does not have the times of rank 0: line 6 of the log is aten::silu at f.py:3, and there the trace has aten::relu of [6,8]
```

- **Both runs must do the same.** Leave out everything else between `with profile` and its end, besides the barrier at the beginning.
- **Wait for all communication** before the profiler ends. Otherwise its end is not in the file.
- **Every rank needs a file,** and `record_shapes=True`.

`moonlet follow` does not read these files.

## Limits

- Communication is only read from `gloo`. A file with NCCL is refused, and so are `reduce_scatter` on `gloo` and a `DTensor`.
- Two exchanges at once are refused if their work cannot be told apart.
- Make both files with the same program. If only the log is new, or two runs differ only in numbers such as the 1 of `x + 1`, the old times are taken.
- Times of two ranks are compared as if they had one clock. If the ranks ran on computers with other names, or an exchange would end before the last rank began it, each rank begins at 0 instead, and the page says so.
- One run is one sample. The profiler itself takes time too.
