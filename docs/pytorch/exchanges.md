# Exchanges and their order

[`plan.follow`](answers.md) looks at what the ranks send to each other, and in which order. These are `different`, although PyTorch gives no error:

- **Two exchanges in different orders on two ranks.** With some libraries they wait for each other for ever.
- **A result that is used before `wait()`,** also if its numbers are right, and a tensor that is written before it.
- **An exchange that the plan has and the run leaves out,** or a collective that the plan does not have. Only [handing out an input](broadcast.md), a `broadcast` of what all have anyway, or a collective in a group of one rank is no mistake.
- **A message without a receiver,** and a `recv` of another size.

If all ranks have the same order and the plan has another one, that is a note. Collectives in groups of one rank do not count, unless the plan has one over several ranks instead: that is `different`.

## An exchange of another kind

A run can do one exchange of the plan with one of another kind that gives every rank the same value. That is `matches`, with a note:

```text,wrap
all_gather and a sum for nvswitch:ar1, which is an all_reduce in the plan. A rank gives 192 bytes and gets 384, and in the plan it gives 192 and gets 192
```

| In the plan | In the run |
|---|---|
| `all_reduce` | `all_gather` of the parts, and a sum of all of them: `sum(parts)`, `parts[0] + parts[1]`, `torch.stack(parts).sum(0)`, `out.view(n, …).sum(0)`, in any order |
| `all_reduce` | `reduce_scatter`, if each rank then goes on with its own piece of the sum, or if an `all_gather` puts the pieces together. `reduce_scatter_tensor`, or a list with a tensor for each rank |
| `all_gather` | `all_reduce` of the pieces, each where it belongs among zeros: `a = torch.zeros(…); a[4:8] = x`, `F.pad`, `torch.cat` with zeros |
| `all_gather` | `all_to_all`, if each rank then goes on with its own piece of what the others have: `all_to_all_single` with parts of the same size, or a list with a tensor for each rank |
| `all_to_all` | `all_gather` or `all_reduce` as above, if each rank then goes on with the piece that it has in the plan |

- **The same ranks and pieces, and one call for one line.** With another group, a wrong part or piece, or one rank that does it differently, the answer is not `matches`.
- **Every rank has to add up the parts.** Until then nothing else is known of them. If they go into something that is not in this table, such as `parts.roll(1, 0)`, only the cells of the result are compared.
- **Not for** a gather over more ranks than the line has, messages, pieces of an axis that is padded, and a sum of some parts that is joined with other sums.

`reduce` and `gather` are not known yet, and the answer is mostly `unclear`. A `scatter` is known if it [hands out an input](broadcast.md#each-rank-cuts-its-piece).

## Other steps than in the plan

A run can add or gather in one step what the plan does [level by level](../placements/levels.md#a-program-with-one-step), or in another order. That is `matches` with a note, if every rank ends with the same cells and each part of a sum once.

## Messages

`dist.send`, `isend`, `recv`, `irecv` and `batch_isend_irecv` are paired in their order, and compared with the `send` lines of the plan. If their tags are in another order, or a `recv` takes messages from any rank, the answer is `unclear`. A message that the plan does not have is named, and the answer is then not `matches`.

## Tensors that are not contiguous

`dist.all_reduce` can give wrong numbers, without an error, for a tensor with gaps in memory, or with its cells in another order than on the other ranks: `y[:, :4]`, or `y.t()` on some of the ranks only. Gloo does this, also in `broadcast`, `reduce`, `scatter`, `reduce_scatter` and `all_to_all_single`. NCCL stops with `Tensors must be contiguous`. Call them on `y.contiguous()`, or the answer is `unclear`.

## More

- **Pieces of several sizes.** The ranks can have them as they are, or pad them to one size. A sum over the padding needs it to be 0 ([more](padding.md)).
- **`is_completed()`.** If the program finds out in another way than `wait()` whether a collective is done, the answer is `unclear`. With NCCL, `torch.cuda.synchronize()` counts as a wait.
- **The number of exchanges** is compared if what they exchange is not known. If a rank sends fewer cells and fewer bytes than the plan says, the answer is `different`.
- **Order of sums.** A log does not say in which order a library adds. If the plan promises one, there is a note.
