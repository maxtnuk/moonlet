# Limits of the pages for a browser

What [the page of a plan](../plan/page.md), of [several plans](../plan/compare.md#on-one-page) and of [a run in PyTorch](../pytorch/page.md) does not show.

## Every page

- More than 25000 lines are refused.
- `every device by itself` draws each other piece. With 1024 devices, the page is long.
- A plan with an instruction of your own is [drawn from Rust](../extending/communication.md).

## Times of a plan

- [Several memories](../plan/memory-times.md) can have estimated times, but no measured ones: `moonlet run` only imitates them.
- [Named programs](../running/kinds.md) have only the order, no times.
- Measured times are for a page with one plan.

## Several plans

- All plans of a page must read the same tensors and return the same, with the same sizes. Whether they compute the same, [`Plan.same`](../comparing.md) tells.
- Values are matched by their names, and nothing else.

## A run in PyTorch

- A recording has the order and no times, so every operation is as wide as another, and so is a folded module. [Another run with `torch.profiler`](../pytorch/times.md) has the times.
- One page is for one run.
- Operations at the same line of the program are drawn as one line. If the ranks have cells of different values there, each value stands by itself.
- What is computed outside of every module, such as a backward pass, is not folded.
- Texts of errors are shown without the folders of the files in them. Other text, such as names, is shown as the recording has it.
- A folder with `rank0.rec` and with a model or a plan is refused: put the recording into a folder of its own.

## Values with a `?`

The page does not know which cells these are.

- After an operation that is not known here, such as one with random numbers, and after messages, `all_to_all` and `reduce_scatter`, values have a `?`. So do pieces of several sizes.
- A piece can also lose its place in the whole, such as in `tril` of some rows, or in `silu` of a part of a sum. What is computed from it has a `?` too, and the page names the line where that happened.
- A `?` can be the only sign of a mistake. If every rank adds the bias before the `all_reduce`, or if the `all_reduce` before a norm is missing, nothing stands out, and the values after it have a `?`.

## Times of a run

- Communication is only read from `gloo`. A file with NCCL is refused, and so are `reduce_scatter` on `gloo` and a `DTensor`.
- Two exchanges at once are refused if their work cannot be told apart.
- Times of two ranks are compared as if they had one clock. If the ranks ran on computers with other names, or an exchange would end before the last rank began it, each rank begins at 0 instead, and the page says so.
- One run is one sample. The profiler itself takes time too.
