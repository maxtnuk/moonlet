//! A device with an NVIDIA GPU, for `moonlet run --device-program chip=<this file>`.
//!
//! `CUDA_DEVICE_KERNELS` is the folder with `kernels.json`. The values take no more memory of the GPU than the
//! topology gives this device. `CUDA_DEVICE_MIB` can make that less, and is the only limit if the topology has no `memory` lines.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let folder = std::env::var_os("CUDA_DEVICE_KERNELS").map_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/compiled")), PathBuf::from);
    let limit = match std::env::var("CUDA_DEVICE_MIB").map(|n| n.parse::<usize>().map(|n| n << 20)) {
        Err(_) => usize::MAX,
        Ok(Ok(n)) => n,
        Ok(Err(e)) => return stop(&format!("CUDA_DEVICE_MIB: {e}")),
    };
    match cuda::Cuda::new(&folder, limit) {
        Ok(device) => moonlet_device::interpret(&device),
        Err(e) => stop(&e.to_string()),
    }
}

fn stop(text: &str) -> ExitCode {
    eprintln!("{text}");
    ExitCode::FAILURE
}
