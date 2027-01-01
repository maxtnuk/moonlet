# Limits of a comparison with PyTorch

What [`plan.follow`](../pytorch.md) refuses, does not understand, or cannot see. With which versions and programs it has been tried is under [Status](../status.md#checking-pytorch-programs).

- **It checks one forward call,** and not speed.
- **It does not know every operation** ([what it knows](../pytorch/known.md)). If it meets another one, it tries to compute small tensors with random inputs, and says `different` or `looks equal`. It cannot compute every operation of PyTorch: with the others the answer is `unclear`, also for a right program. [The reasons](../pytorch/unclear.md).
- **It does not know the answer for many right programs,** and calls some of them `different`. In the tests with [`inputs=`](../pytorch/weights.md) it called no wrong one right: [how often, for random programs and reported bugs](../benchmarks/mistakes.md).
- **PyTorch 2.14 to 2.16 only,** because `Recorder` uses parts of PyTorch that are not public.

## Plans that are refused

- with sizes that are known only later
- with several programs
- with other communication than `all_reduce`, `switch_reduce`, `all_gather`, `all_to_all` and `send`
- with a `send` of a part of a sum.

## Exchanges that do not become `matches`

These are not understood in a run:

- a `broadcast` in the place of another exchange, such as one from each rank for an `all_gather`;
- a `broadcast` of a value that was computed first, such as `2 * w`, if the plan does not have it on every rank;
- a `broadcast` of a part of a tensor, such as `x[:4]`;
- `reduce`, `gather`, `scatter_object_list`, and a `scatter` of anything but the pieces of [an input](../pytorch/broadcast.md).

The answer is then mostly `unclear`, also if the numbers are right, and [says which call it is](../pytorch/unclear.md). An exchange of another kind is understood in some cases, such as a `reduce_scatter` for an `all_reduce` ([more](../pytorch/other-exchanges.md#an-exchange-of-another-kind)).

## A dry run

[`dry_run`](../pytorch/dry-run.md) has tensors without numbers. Besides what follows from that:

- **These work on devices, and stop a dry run:** `dist._coalescing_manager`, `torch.save` of a tensor, a `DTensor` from `randn` on a mesh of CPUs, and a `DeviceMesh` that `main` makes from a tensor. Make the mesh with `init_device_mesh`, or from a list.
- **It does not notice** a NumPy array that was taken from a tensor before the program wrote to the tensor. The array still has the old numbers.

## What no answer shows

- **Wrong cells of an input,** if they were wrong before the `Recorder` was open and you do not give `inputs=`.
- **A kernel that computes something wrong.** The recording has operations, and not their results.
- **What did not run:** other branches, other sizes, other numbers of ranks.
- **What the recording does not have,** such as [operations of other threads](../pytorch/recording.md).
- **Backward passes.** Only inference has been tried.
- **A mistake in the model.** Then a right program is `different`, or one with the same mistake `matches`. [Compare the model with the layer](../pytorch/model.md) first.
