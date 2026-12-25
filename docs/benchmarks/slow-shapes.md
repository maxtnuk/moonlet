# Shapes that are slow on a GPU

How a placement divides the axes also decides how fast each GPU computes. Two cases cost much more than they look. Both were measured with PyTorch 2.16 on an RTX PRO 6000 Blackwell.

## Odd sizes

In `bf16` and `f16`, a `matmul` took about twice as long if the axis that it sums over, or the columns of its result, had an odd size:

![Columns for 4,088 to 4,104 columns. Each odd number takes 0.41 ms, twice as long as the even ones.](odd-sizes.svg)

| | slower than a multiple of 8 |
|---|---|
| an odd size | 1.6 to 2.2 times |
| an even size that is no multiple of 8 | 1.1 to 1.3 times |
| any number of rows | not slower |
| any size in `f32` | up to 1.2 times |

**Look at the size on each device.** An axis of 8,186 is even, and half of it is 4,093. It costs nothing to compute with 4,096 columns and to cut off three: this took 0.19 ms too. The estimates of Moonlet do not know about odd sizes.

## A softmax along an axis in the middle

PyTorch takes a `softmax` cell by cell if its axis is not the last one in memory. For 4,096 × 4,096 cells in `f32`:

| | time |
|---|---|
| along the last axis | 0.08 ms |
| along the first axis | **1.69 ms** |
| the same, with a copy that makes the axis the last one, and a copy back | 0.16 ms |

The `softmax` of attention is along the last axis, and still took twice as long as the size of its values explains. PyTorch first copies what a product of several heads gave. The [estimates](../cost.md) count both.
