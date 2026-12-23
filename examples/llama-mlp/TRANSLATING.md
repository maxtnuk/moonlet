# Translating a module

Instructions for whoever writes the `.logical.moonlet` file of a PyTorch module, a person or an agent. [README.md](README.md) has a finished example, and the [reference](../../crates/frontend/logical/README.md) has all operations.

**Look at**

1. `forward`, and every function that it calls. Take only the branches that these settings use, and write down which settings those are.
2. The names and shapes in `state_dict()`. `nn.Linear` keeps {out, in}, and may have a bias. Also every `register_buffer`: one with `persistent=False`, often a mask or the tables of a rotary embedding, is not in `state_dict()`.
3. The axes. Give each a name for what it means, not for its place. Follow them through every `view` and `transpose`: with names, most of these disappear.
4. Constants, element types and conversions, such as the `eps` of a norm or a softmax in `float32`.

**Write** one line for each step, in the order of `forward`, with its names. Do not replace an operation by something similar.

- **An operation that is not there** can be defined with [an `op` line](../../crates/frontend/logical/README.md#operations-of-your-own), such as `op sigmoid x{*} -> {*}`. That is enough for `moonlet compile`. To run it, [a device program](../../docs/extending.md#an-instruction) has to compute it. If an `op` line cannot say it, stop and say which line of the module it is.
- **A number** stands in the formula: `scores / sqrt(size(hd))`, `x * 0.5 + 1`. Only a table of numbers has to be an input, and only if no formula makes it.
- **`k.repeat_interleave(3, dim=1)`** on the heads needs no line. Take the heads of `q` apart, `q = unflatten(q, head -> kv, rep:3, hd)`, and leave `rep` out of `k` and `v`: all three of a group then read the same one.
- **`split`, `chunk`, `narrow` and `x[:, a:b]`** are `cut`: name all parts of the axis, also those that nobody reads. **`torch.cat`** is `join`. For equal parts that are then computed in the same way, an axis is better: `unflatten(x, hd -> r:2, j)`.
- **A causal mask**, `triu` or `is_causal=True`, is a condition: `rename(k, tok -> t where t <= tok)`, and the same for `v`. Any other mask that is added is an input, `softmax(scores + mask, over=t)` with 0 and -inf.
- **Rotary positions** come from `position(tok)`, which counts from 0. If the module is given a start or the numbers themselves, they are an input, `pos : {tok} i32`. First see how the module pairs the cells of a head:

  ```text
  # x1, x2 = x.chunk(2, -1) and cat((-x2, x1), -1): cell i with cell i + hd/2
  x = unflatten(x, hd -> r:2, j)
  y = flatten(x * cos(angle) + rotate_half(x, axis=r) * sin(angle), r, j -> hd)

  # x[..., 0::2] and x[..., 1::2]: neighbours
  x = unflatten(x, hd -> j, r:2)
  y = flatten(x * cos(angle) + rotate_half(x, axis=r) * sin(angle), j, r -> hd)
  ```

  The angle has one entry for each pair: `angle = outer(convert(pos, to=f32), freq)`, with `freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))`. That number is ln(10000), for a module whose base (`theta`) is 10000. Put in the logarithm of its own: a formula cannot take one, and with a wrong base the values are only a little off.
- **A cache** that the module writes in place is a new value: `kc = kc[ctx=slot <- k]`, with `slot : {tok} i32` for the places. These are often the positions of the rotary embedding too, so one input is enough: start, start + 1, …. What it reads up to there is `rename(kc, ctx -> t where t <= slot[tok])`.
- **Several results** can be written and checked, but not compiled yet. Return one at a time, each in its own file. The warning `nothing reads y` is then right and does no harm. Every result file has the name of the function, so give each run its own `--results` folder.
- **Calls with different numbers of tokens** need one file: `dim tok: ..11` is [an upper bound](../../crates/frontend/logical/README.md#sizes-that-differ-from-run-to-run).

**Check**

1. Make a small module with random weights. Give every axis another size: a square weight that is transposed by mistake fits, and one that is not square fails. Sometimes the module does not allow it: with `d = h * hd`, the weights of `q` and of the output are always square. Then only the values can show the mistake, so exchange these two in step 5. The pairs of a rotary embedding are an axis of 2, so take no other axis of 2.
2. Save the weights, an input and the result. An input of the function is read from `x.npy`, and the weight `p.wq` of a group from `p_wq.npy`. Do not take ones or zeros, with which many wrong models are right.
3. `moonlet logical` must accept the file. Run it on one chip and compare shape and values, as in [step 2](README.md#2-the-same-as-a-model). For `float32`, a difference of about 1e-6 of the largest cell is rounding.
4. With a cache or a start, compare a second call too, with the caches that the first one gave. If the positions are wrong, the first call can still be right, because it starts at 0.
5. See the check fail: exchange two weights in the file, and compare again. Then undo it.
6. If values differ, let both sides return an earlier step, until the first one that differs is found. Do not raise the tolerance.

**Report** the file, the largest difference, the settings that it holds for, and what was left out: dropout, other branches.
