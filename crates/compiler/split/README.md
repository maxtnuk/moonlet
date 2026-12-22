# moonlet-split

From a system IR file to one program for each device, and back. Devices that do the same share a program. This crate works on texts; the command `moonlet split` writes the files.

```rust
let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8} f64 ^
  return x
";
let files = moonlet_split::split(system).unwrap();
assert_eq!(files.keys().collect::<Vec<_>>(), ["p0.prog", "run.plan", "system.moonlet"]);
assert_eq!(moonlet_split::join(&files).unwrap(), system);
```

- How to use the command: [One program per device](../../../docs/running.md#one-program-per-device).
- The format of the files, which is provisional: [Tools reference](../../../docs/tools-reference.md#device-programs).
- Running such programs: [moonlet-runtime](../../runtime/runtime/README.md).
