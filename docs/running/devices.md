# Start the devices one by one

`moonlet run` starts one process for each device. They find each other at one address, and send values over the loopback network:

```text
moonlet run programs --inputs in --results out --device 0 --join 127.0.0.1:7000
moonlet run programs --inputs in --results out --device 1 --join 127.0.0.1:7000
```

This is what `moonlet run` does by itself without `--device`, and what a cluster manager would call. `--timeout <seconds>` (30 if not given) says how long a device waits until all are there. [`moonlet run`](../commands/run.md) has all options.

## How they meet

- **Meeting.** Device 0 listens at the address; port 0 means any free one, which it prints. All compare the fingerprint and the number of devices. A difference, a device that appears twice, and one that does not appear in time are errors on all devices.
- **Only loopback addresses are accepted,** because the connections are neither authenticated nor encrypted.

## If a device fails

- **Failures.** A device that fails tells the others why. If a process dies, whoever waits for it stops with an error that names it. A device that hangs without ending is not noticed.
- **No process stays behind.** Devices that do not stop by themselves are ended after two seconds. If the `moonlet run` that started them is killed, they end too: it sets `MOONLET_STOP_ON_EOF`, and with this variable a device ends when its standard input does.

## A recording of `moonlet run`

`--record` writes `device<k>/<binary>.<id>.npy` for every value that a device received (in a loop with the round, `noc.lp1_0_ar1.npy`), and `device<k>/recording.txt`. `--replay` takes the values from there, and gives the same bits if the inputs are the same. The recording does not contain the inputs, so it does not notice other ones. It is not the [recording of a PyTorch program](../pytorch/record.md), which `plan.follow` reads.

## Run one device alone

With a recording of `moonlet run`, one device can run again without the others and without a network, and gives the same bits. First, all of them run with `--record recording`:

<!-- run: moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out --record recording -->
```console
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} f64 ^ → out/y.npy
```

Then device 1 alone, with `--device 1 --replay recording`:

<!-- run: moonlet run examples/matmul-2-chips.system.moonlet --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone -->
```console
device 1: y → alone/y.device1.npy
```

<!-- run: cmp out/y.device1.npy alone/y.device1.npy && echo same | diff - <(echo same) -->

`out/y.device1.npy` and `alone/y.device1.npy` are the same file, bit for bit.
