//! The device of `main.rs` with a second memory of 512 KiB, for a topology with `memory scratch of core  scratchpad size=512KiB  from …`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&f32_memory::Single::with("scratch", 512 << 10))
}
