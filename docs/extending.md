# What you can add

You can add an instruction, an element type, a kind of device, a transport or a compiler pass without changing a crate of Moonlet. Mostly you copy an example, a crate of its own, and change it:

| You want to add | Page | Example | Does the `moonlet` command know it? |
|---|---|---|---|
| an instruction that every device computes alone | [Add an instruction](extending/instruction.md) | [`sort-top-k`](../examples/sort-top-k) | it checks and splits it; to run it, give it your device program |
| the rules for dividing such an instruction | [Definition of an instruction](extending/definition.md) | [`conv-2-chips`](../examples/conv-2-chips.system.moonlet) | yes |
| an instruction that communicates | [Add a communication instruction](extending/communication.md) | [`reduce-scatter`](../examples/reduce-scatter) | no, use it from Rust |
| an element type | [Add an element type](extending/element-type.md) | [`nvfp4`](../examples/nvfp4) | no, use it from Rust |
| a kind of memory | [A kind of memory](extending/element-type.md#a-kind-of-memory) | in the documentation of `moonlet::memory` | no, use it from Rust |
| another kind of device | [Write a backend](extending/device.md) | [`cuda`](../examples/cuda/src/lib.rs) | yes, with `--device-program` |
| a device that keeps values in its own memory | [With memory of its own](extending/device.md#with-memory-of-its-own) | [`f32-memory`](../examples/f32-memory) | yes, with `--device-program` |
| another way to communicate | [Write a transport](../crates/runtime/runtime/README.md#write-a-transport) | [`moonlet-tcp`](../crates/runtime/tcp) | no |
| a step of the compiler | [Write a compiler pass](extending/pass.md) | [`drop-unread`](../examples/drop-unread) | no, use it from Rust |

To read, check or write plans in a program of your own, see [Use Moonlet as a library](../crates/moonlet/README.md#read-and-check-plans-in-a-program). To change Moonlet itself, start with [Crates of Moonlet](../CONTRIBUTING.md#crates-of-moonlet).

A model that only needs a formula of its own does not need any of this: write [a function in the model](models/operations.md#not-in-the-list).
