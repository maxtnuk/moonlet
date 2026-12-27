# See what each device does

A line of a plan is about all devices at once. `moonlet show` prints what that means for each of them. It is a command that is [installed separately](../install.md#the-command-moonlet). With only the Python package, `print(plan)` [says it in short](../plan.md#without-a-browser), and a click on a value in the page of [`plan.show`](page.md) which cells each device has.

Without an option it shows all, with one column for those that do the same. In [`prep-2-chips.system.moonlet`](../../examples/prep-2-chips.system.moonlet), a CPU prepares the input for two chips. `moonlet show` says of this plan:

<!-- run: moonlet show examples/prep-2-chips.system.moonlet -->
```console
examples/prep-2-chips.system.moonlet: 3 devices, 2 different programs

         devices 0 1 (serve)                 device 2 (prep cpu:0)
load     ·                                   2 values, 576
compute  ·                                   1: matmul
mv1      move x                              move x  tok:8 hidden:4, 256  2→0 1
         tok:8 hidden:2(4), 128
         2→0 1
load     1 value, 256                        ·
compute  1: matmul                           ·
ar1      all_reduce y                        ·
         tok:8 ffn:16, 1024
         among 0 1
return   y                                   ·

in all   pcie ×1, gives 0, makes 128         pcie ×1, gives 256, makes 0
         nvswitch ×1, gives 1024,
           makes 1024
held     2048, at ar1                        832, at m1
```

- A row with a name, such as `ar1`, is communication: the instruction, the shape and the bytes on one device, and who takes part. `2→0 1` means that device 2 sends to devices 0 and 1.
- `compute` is everything between two such rows, and `·` means that these devices do nothing there.
- `gives 16, holds 32` in such a row are the bytes on one device before and after it. After an `all_gather`, and on both sides of an `all_to_all`, they include its own piece, which nobody sent. One number means that both are the same.
- `in all` adds up, for each kind of link, what one device gives, and the values that the communication makes on it.
- `held` is the most that a device has at once. If the topology has memories, each has a row instead.

[The page of a plan](page.md) has a frame for each program, on one time.

<!-- run: moonlet show examples/prep-2-chips.system.moonlet --html programs.html 2>&1 | diff - <(printf '%s\n' 'programs.html: open it in a browser') -->

<!-- page: programs.html at step 2 -->

At **step 2**, `pcie:mv1` takes `x` from the CPU, and each chip gets its half.

With `--device 1`, `moonlet show` prints device 1 step by step, here [of another plan](../../examples/matmul-4-cores.system.moonlet), for four cores:

<!-- run: moonlet show --device 1 examples/matmul-4-cores.system.moonlet -->
```console
device 1  core:1      7 steps, the same on devices 0-3
its cells: h 128..255 of 512
step            from    makes     shape here(whole)   bytes  dram ×4 scratch
ld1  load               x         tok:64 h:128(512)  32 KiB  128 KiB       0
ld2  load               W         h:128(512) o:512  256 KiB 1152 KiB       0
cp1  copy       ld1     x.s       tok:64 h:128(512)  32 KiB 1152 KiB  32 KiB
cp2  copy       ld2     W.s       h:128(512) o:512  256 KiB 1024 KiB 288 KiB
m1   matmul     cp1 cp2 product.s tok:64 o:512      128 KiB        0 416 KiB
cp3  copy       m1      product.p tok:64 o:512      128 KiB  512 KiB 128 KiB
ar1  all_reduce cp3     product   tok:64 o:512      128 KiB 1024 KiB       0
     └ with 0 2 3, over noc
returns product
most in dram: 1152 KiB of 16 GiB for 4 devices, at ld2: W 1 MiB, x 128 KiB
most in scratch: 416 KiB of 512 KiB, at m1: W.s 256 KiB, product.s 128 KiB,
    x.s 32 KiB
```

- `h:128(512)`: the device has 128 of 512 cells.
- `from` names the steps that made the inputs. It is left out if the table would be too wide.
- The last columns say what is in each memory during a step, counted as in [`moonlet check --memory`](memory.md). `dram ×4` is shared by four devices, and has the bytes of all of them.
- Steps that are repeated for every layer are shown once, with `@l` for the layer.

[`moonlet show`](../commands/show.md#what-the-tables-say) has the details of these tables.
