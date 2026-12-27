# Estimates and two real GPUs

3,140 plans were estimated, and run with PyTorch and NCCL on two GPUs of one computer.

- **Which placement is the fastest?** The estimate was right, or lost less than 5 %, in 419 of 433 cases.
- **How long does it take?** 80 % of the plans took between 0.87 and 1.25 times as long as estimated.

![Most plans took 0.8 to 1.1 times as long as estimated. 93 of 3,140 took more than 1.5 times as long.](estimates.svg)

The plans are forward passes of one or two layers with random numbers: MLPs, attention, and a block with both, in `f32`, `bf16` and `f16`, from 0.01 to 347 ms. The GPUs are RTX PRO 6000 Blackwell, connected by PCIe 5. [`Hardware.measure`](../cost/estimate.md#measure-a-gpu) gave the speeds of the GPUs, and a `send` of 256 MB that of the link: 25.9 GB/s, and a latency of 33 µs.

**Two rules came from these plans:** how long a [`softmax`](slow-shapes.md#a-softmax-along-an-axis-in-the-middle) takes along an axis in the middle, and in attention. The large layers and the multiples of 64 were not used for that. Of these 1,160 plans, 94 % were within 25 % of the estimate, and 89 % without the rule for attention. The other rule changes nothing in them.

## By size and by layer

One line of the plan after the other, without overlap. −5 % means that the estimate is too short.

| | plans | middle error | 80 % of the plans |
|---|---|---|---|
| eight sizes, all powers of two | 672 | +3 % | −17 % to +16 % |
| random sizes, multiples of 64 | 606 | +6 % | −5 % to +17 % |
| any random sizes | 1,098 | −5 % | −24 % to +13 % |
| large layers, up to 350 ms | 554 | +2 % | −25 % to +12 % |
| [divided again](../placements/again.md) in the middle | 210 | 0 % | −13 % to +13 % |

By kind of layer:

| | plans | middle error | 80 % of the plans |
|---|---|---|---|
| MLP | 432 | +2 % | −19 % to +13 % |
| MLP with a gate and a norm | 856 | +3 % | −26 % to +17 % |
| two MLPs | 900 | +3 % | −20 % to +15 % |
| attention | 420 | −4 % | −13 % to +14 % |
| attention and an MLP | 392 | −2 % | −14 % to +12 % |

The other 140 plans are only in the row "divided again".

A second run of the first 672 plans: half of the times were within 0.2 %.

## Which placement is faster

If two placements on the two GPUs differed by more than 10 %, the estimate had them in the right order in 2,064 of 2,094 pairs. For all 89 large layers, and all 74 with multiples of 64, its choice was the fastest or lost less than 5 %. Its worst choice took 0.24 ms instead of 0.04, with 128 tokens.

## What was estimated badly

- **Odd sizes** in `bf16` and `f16`: a `matmul` takes [twice as long](slow-shapes.md). Many random plans have them.
- **Many pieces.** [Too many of them](communication.md#communicate-while-computing) take longer than estimated, and those of a small layer less.

Not tried: another kind of GPU, more than two of them, and several computers. **No whole model** has been timed and compared with its estimate.
