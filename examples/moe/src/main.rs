//! A device that knows `top_k`, `top_softmax` and `experts`, for `moonlet run --device-program chip=<this file>`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&moe::backend())
}
