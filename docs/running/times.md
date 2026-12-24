# How long each line takes

```text
moonlet run <system file or folder> --times (--inputs <folder> | --random <seed>) [--repeat <number>] [--results <new folder>]
```

[Comparing](../comparing.md#where-the-time-goes) has an example.

**These are the times of this computer: its CPU and its loopback network, not those of the hardware that the topology describes.** They do not say which of two placements is faster on real chips and links.

- **Runs.** The program runs once to warm up. Then it runs 10 times (or the number of `--repeat`) with a clock at both ends of every line, and as many times without, in turns.
- **Times** are the median, the quartiles and the extremes. Sums per device add up medians, so the parts need not give the whole exactly.
- **Waiting and moving.** In communication, a device waits until the last device that it needs has reached the instruction. The rest of its time is moving data, and adding. `waits_for` is the device that came last most often, if there was waiting in at least half of the runs.
- **Reading files** is part of the run, and is shown on its own. Starting the processes, checking the programs and connecting are not, and are given as one number.
- **What measuring costs** is shown in two ways: whole runs with and without clocks, and the number of clock readings times the time of one.
- **Memory.** The peak of the process (only on Linux; it contains the program itself), and the most bytes that the values of the device need at once.
- **The last line is JSON**: `warning`, `runs`, `whole_us`, `whole_without_clocks_us`, `clock_reading_us`, `start_us`, `longest`, `devices` and `instructions`. All times are in microseconds. If it fails, there is no JSON and the exit code is 1.
- **Not done:** [executables](../commands/build.md) and other device programs are not timed.
