# Run one device alone

`--record` stores what every device receives. With that, one device can run again without the others and without a network, and gives the same bits:

```console
$ moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out --record recording
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ moonlet run examples/matmul-2-chips.system.moonlet --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone
device 1: y → alone/y.device1.npy
$ cmp out/y.device1.npy alone/y.device1.npy && echo same
same
```

[Start the devices one by one](devices.md#a-recording) says what is in a recording.
