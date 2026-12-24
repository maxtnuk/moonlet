# Make one program for each device

`moonlet split` writes what each device has to do. Both chips of the example, the product of [Read a plan](../plan.md), do the same, so there is one program. In a pipeline there are several. `devices.txt` says which device runs which.

```console
$ moonlet split examples/matmul-2-chips.system.moonlet -o parts
parts: devices.txt p0.prog system.moonlet
$ cat parts/p0.prog
moonlet device program (provisional)
source fnv1a64:07bca1330a6790a1
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
$ cat parts/devices.txt
moonlet devices (provisional)
source fnv1a64:07bca1330a6790a1
device 0 chip:0 runs p0
device 1 chip:1 runs p0
```

`moonlet show --text` is the way back. It does not trust the folder: it checks every file against `system.moonlet` and prints the text put together from the programs.

```console
$ moonlet show --text parts | cmp - examples/matmul-2-chips.system.moonlet && echo same
same
```

The files are generated and not meant to be edited. Their format is provisional ([`moonlet split`](../commands/split.md#the-folder)).

`moonlet run`, `build`, `check` and `show` take such a folder in the place of the plan. If you give them the plan, `run` and `build` split it by themselves into a temporary folder.
