# moonlet compile

```console
$ moonlet compile --help
moonlet compile: a system file from a placement, and the model and topology that it names

usage:
  moonlet compile <placement> [-o <new system file>] [--print-after <pass>] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
  moonlet compile --list-passes

  -o <new system file>  where it goes; it is printed if this is left out
  --print-after <pass>  also print the program after this pass, or after all
  --stop-after <pass>   give the program after this pass
  --loops               keep layers that are alike as a loop
  --times               how long every pass takes
  --threads <number>    for compiling; the result does not depend on it
  --no-same             do not compare the result with the model
  --list-passes         the names of the passes

The result is compared with the model as moonlet same does. If it computes something else it is not written, and if that cannot be told there is a warning.
What happens on the way goes to the standard error.
```

## An example

```console
$ moonlet compile examples/llama-mlp/two-chips.place.moonlet -o plan.system.moonlet
$ tail -n 4 plan.system.moonlet
  chip:e2: mul wide_silu[tok, ffn/chip], wide_dot_2[tok, ffn/chip] → wide : {tok:6, ffn:16/chip} f32  after(chip:e1, chip:m2)
  chip:m3: matmul wide[tok, ffn/chip], down[hidden, ffn/chip] contract=ffn → mlp.p : {tok:6, hidden:4} f32 +chip  after(chip:e2, chip:ld4)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:6, hidden:4} f32 ^  after(chip:m3)
  return mlp
```

The model and the topology are not named in the command, because the placement names them. What a placement can say, and what the compiler makes of it, is in [placements](../../crates/compiler/compile/README.md).
