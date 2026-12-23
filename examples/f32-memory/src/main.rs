//! A device with `f32` memory, for `moonlet run --device-program chip=<this file>`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&f32_memory::Single::default())
}
