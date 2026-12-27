# Measure a plan on this computer

`moonlet run --times` runs a plan 10 times and says how long every instruction takes on every device. The last line is JSON with the same numbers and more; it is left out here. For [a product on two chips](../../examples/matmul-2-chips.system.moonlet):

<!-- run: moonlet run examples/matmul-2-chips.system.moonlet --times --random 1 | sed '$d' -->
```console
These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.
2 devices, 10 runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter

device  instruction                            median  middle half  waiting   own  waits for
0       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
0       chip:ld2      load (read file)            5.1      5.0–5.1            5.1
0       chip:m1       matmul (compute)            2.5      2.3–2.7            2.5
0       nvswitch:ar1  all_reduce (collective)    19.1    18.3–21.5      3.3  15.6  device 1
1       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
1       chip:ld2      load (read file)            5.1      5.0–5.7            5.1
1       chip:m1       matmul (compute)            2.7      2.3–3.1            2.7
1       nvswitch:ar1  all_reduce (collective)    19.9    18.4–21.7      0.0  19.9

device   all  files  compute  waiting  moving  rest   memory  values
0       39.1   15.5      2.5      3.3    15.6   2.1  4.7 MiB  2.0 KiB at nvswitch:ar1
1       39.7   15.5      2.7      0.0    19.9   1.6  4.8 MiB  2.0 KiB at nvswitch:ar1
memory: the most that the process had, with the program itself; values: the most that the values of the program need at once

longest without waiting and files: nvswitch:ar1 on device 1, 19.9 µs
a whole run: 42.5 µs (41.7–44.4)
  without clocks at the lines: 48.0 µs (40.6–53.5); reading the clocks takes at most 0.1 µs per device
not in it: 2987.5 µs to start the processes, to check the programs, and to connect
```

`own` is the time without waiting: computing, or moving data. In a pipeline, `waits for` leads to the device that holds up the others.

**These are the times of this computer: its CPU and its loopback network, not those of the hardware that the topology describes.** They do not say which of two placements is faster on real chips and links.

- **Runs.** The program runs once to warm up. Then it runs 10 times (or the number of `--repeat`) with a clock at both ends of every line, and as many times without, in turns.
- **Times** are the median, the quartiles and the extremes. Sums per device add up medians, so the parts need not give the whole exactly.
- **Waiting and moving.** In communication, a device waits until the last device that it needs has reached the instruction. The rest of its time is moving data, and adding. `waits_for` is the device that came last most often, if there was waiting in at least half of the runs.
- **Reading files** is part of the run, and is shown on its own. Starting the processes, checking the programs and connecting are not, and are given as one number.
- **What measuring costs** is shown in two ways: whole runs with and without clocks, and the number of clock readings times the time of one.
- **Memory.** The peak of the process (only on Linux; it contains the program itself), and the most bytes that the values of the device need at once.
- **The last line is JSON**: `warning`, `runs`, `whole_us`, `whole_without_clocks_us`, `clock_reading_us`, `start_us`, `longest`, `devices` and `instructions`. All times are in microseconds. `middle_run_us` of an instruction is when it began and ended in one run, the one that took as long as the median. If it fails, there is no JSON and the exit code is 1.
- **Overlap.** With `--overlap`, lines of one device run at the same time. Then a line under the tables says how much of the time with communication a device also computed or read files: the hidden part. In the JSON these are `communicating_us` and `hidden_us` of each device. Communication inside a loop is not counted there, because the loop is one line. Loopback needs the same CPU as computing, so less is hidden here than on hardware whose links work by themselves.
- **[What is not timed](../limits/running.md#times).**

To estimate times for other hardware from the bytes and multiplications of each instruction, see [Find a fast placement in Python](../cost/estimate.md).
