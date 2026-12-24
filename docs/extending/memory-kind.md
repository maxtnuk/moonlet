# Add a kind of memory

A line such as `memory scratch of core  scratchpad size=512KiB  from dram` names a kind of memory ([SPEC 1.2](../../SPEC.md#12-the-system-file)). The verifier asks it who fills the memory, which keys its line can have, and how many bytes a piece takes there. A new kind is a type with the trait `moonlet::memory::MemoryKind`, and `moonlet::memory::register` or `Instructions::memories_mut` adds it, as for element types. The documentation of `moonlet::memory` has a complete one, whose rows start on a new line of the memory.
