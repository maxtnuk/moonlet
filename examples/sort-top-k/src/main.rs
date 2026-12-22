//! A device that knows `sort` and `top_k`, for `moonlet run --device-program chip=<this file>`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
