//! A device that knows `nvfp4`: `nvfp4 run <folder> --inputs … --results … --device <number> --join <address>`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret_with(&nvfp4::backend(), &nvfp4::instructions())
}
