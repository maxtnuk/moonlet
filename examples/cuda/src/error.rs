//! Why the device cannot do something.

use crate::driver::DriverError;
use crate::kernel::KernelError;
use moonlet::Name;
use std::path::PathBuf;
use thiserror::Error;

/// Why the device cannot do something.
#[derive(Debug, Error)]
pub enum CudaError {
    #[error(transparent)]
    Driver(#[from] DriverError),
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("{}: {error}", .file.display())]
    File { file: PathBuf, error: std::io::Error },
    #[error("no kernel for '{instruction}' of {types}; there are: {known}")]
    NoKernel { instruction: String, types: String, known: String },
    #[error("the kernel '{kernel}' is compiled for sm_{arch}, but this GPU has the compute capability {major}.x: run build.py with another --arch")]
    Arch { kernel: String, arch: u32, major: u32 },
    #[error("a value needs {size} bytes, but {used} of the {limit} bytes that this device may use are taken: split the value over more devices, or allow more")]
    Limit { size: usize, used: usize, limit: usize },
    #[error("a value needs {size} bytes and the GPU has no more; this device uses {used}: split the value over more devices, or stop other programs that use the GPU")]
    Full { size: usize, used: usize },
    #[error("'{what}' is {value}, and the kernel '{kernel}' cannot take a number like that")]
    Large { kernel: String, what: String, value: usize },
    #[error("the {what} of '{instruction}' has no axis {axis}")]
    NoAxis { instruction: String, what: String, axis: Name },
    #[error("the size of the axis {0} is not known")]
    NoSize(Name),
    #[error("the '{key}' of '{instruction}' is {value}, but the values are of {ty}, so it has to be a whole number that this type has")]
    Whole { instruction: String, key: String, value: f64, ty: String },
    #[error("{ty} does not have a result of '{instruction}': it is too large, or that of no cells")]
    Range { instruction: String, ty: String },
    #[error("no kernel for '{0}' takes values of these sizes: see `multiple` and `needs` in kernels.json")]
    NothingFits(String),
}
