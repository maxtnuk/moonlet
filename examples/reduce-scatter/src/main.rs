//! A device that knows `reduce_scatter`: `reduce-scatter run <folder> --inputs … --results … --device <number> --join <address>`.

fn main() -> std::process::ExitCode {
    moonlet_device::interpret_with(&reduce_scatter::backend(), &reduce_scatter::instructions())
}
