# Other exchanges than in the plan

Your program need not communicate as the plan does. If every rank ends with the same cells, [`plan.follow`](answers.md) says `matches`, and a note says what is different.

## Other steps than in the plan

With one axis over several levels, `{"node,chip": "ffn"}`, the plan adds up and gathers in one step for each level. A PyTorch program often calls `dist.all_reduce(y)` over all ranks once:

```text,wrap
the run adds over all 4 ranks in one step, the plan in two (`nvswitch:ar1`, `ib:ar2`). The last digits can differ
```

- **More steps** than in the plan, or another order, are right too. So a sum can be a `reduce_scatter` in each node, an `all_reduce` between nodes, and an `all_gather`.
- **It is `different`** if a part is left out or added twice, if pieces are joined in another order, or if the plan reads the value between its steps.
- **If one step is** a `broadcast`, a `gather`, messages, or an `all_reduce` of pieces among zeros, the others are not compared: the answer is `unclear` or `looks equal`, unless the result is wrong.
- **An [estimate](../cost/estimate.md) of the plan** is for its own steps, and not for those of the program.

## An exchange of another kind

A run can do one exchange of the plan with one of another kind that gives every rank the same value. The note says what it costs:

```text,wrap
`all_gather` and a sum for `nvswitch:ar1`, which is an `all_reduce` in the plan. A rank gives 192 bytes and gets 384, and in the plan it gives 192 and gets 192
```

| In the plan | In the run |
|---|---|
| `all_reduce` | `all_gather` of the parts, and a sum of all of them: `sum(parts)`, `parts[0] + parts[1]`, `torch.stack(parts).sum(0)`, `out.view(n, …).sum(0)`, in any order |
| `all_reduce` | `reduce_scatter`, if each rank then goes on with its own piece of the sum, or if an `all_gather` puts the pieces together |
| `all_gather` | `all_reduce` of the pieces, each where it belongs among zeros: `a = torch.zeros(…); a[4:8] = x`, `F.pad`, `torch.cat` with zeros |
| `all_gather` | `all_to_all`, if each rank then goes on with its own piece of what the others have: `all_to_all_single` with parts of the same size, or a list with a tensor for each rank |
| `all_to_all` | `all_gather` or `all_reduce` as above, if each rank then goes on with the piece that it has in the plan |

- **The same ranks and pieces, and one call for one line,** or for all lines of a sum in levels. With another group, or a wrong part or piece, the answer is not `matches`.
- **Every rank has to add up the parts.** After anything not in this table, such as `parts.roll(1, 0)`, only the cells of the result are compared.
- **Not for** messages, pieces of an axis that is padded, and a sum of some parts that is joined with other sums.

`reduce` and `gather` are mostly `unclear`. A `scatter` is known if it [hands out an input](broadcast.md#each-rank-cuts-its-piece).
