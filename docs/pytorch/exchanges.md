# Exchanges and their order

[`plan.follow`](answers.md) looks at what the ranks send to each other, and in which order. These are `different`, although PyTorch gives no error:

- **Two exchanges in different orders on two ranks.** With some libraries they wait for each other for ever.
- **A result that is used before `wait()`,** also if its numbers are right, and a tensor that is written before it.
- **An exchange that the plan has and the run leaves out,** or a collective that the plan does not have. Only [handing out an input](broadcast.md), a `broadcast` of what all have anyway, or a collective in a group of one rank is no mistake.
- **A message without a receiver,** and a `recv` of another size.

An order that all ranks share, but not the plan, is a note. Collectives in groups of one rank do not count, unless the plan has one over several ranks instead: that is `different`.

A run can do some exchanges in another way than the plan: [Other exchanges than in the plan](other-exchanges.md).

## Messages

`dist.send`, `isend`, `recv`, `irecv` and `batch_isend_irecv` are paired in their order, and compared with the `send` lines of the plan. With tags in another order, or a `recv` from any rank, the answer is `unclear`. With a message that the plan does not have, it is not `matches`.

## Tensors that are not contiguous

`dist.all_reduce` can give wrong numbers, without an error, for a tensor with gaps in memory, or with its cells in another order than on the other ranks: `y[:, :4]`, or `y.t()` on some of the ranks only. Gloo does this, also in `broadcast`, `reduce`, `scatter`, `reduce_scatter` and `all_to_all_single`. NCCL stops with `Tensors must be contiguous`. Call them on `y.contiguous()`, or the answer is `unclear`.

## More

- **Pieces of several sizes.** The ranks can pad them to one size, or not. A sum over the padding needs it to be 0 ([more](padding.md)).
- **`is_completed()`.** If the program learns in another way than `wait()` that a collective is done, the answer is `unclear`. With NCCL, `torch.cuda.synchronize()` counts as a wait.
- **The number of exchanges** is compared if what they exchange is not known. Fewer cells and fewer bytes than in the plan are `different`.
- **Order of sums.** A recording does not say in which order a library adds. If the plan promises one, there is a note.
