//! A device that computes on an NVIDIA GPU. No crate of Moonlet is changed for it.
//!
//! Every value is in the memory of the GPU, in the format that its type says. The kernels are compiled files: `kernels/build.py` makes
//! them once from Python (Gluon), and this program only starts them. `kernels/README.md` says how it knows what they expect.
//!
//! Nothing waits for the GPU but [`Store::read`]: kernels and copies are put into one stream, which does them in their order.
//!
//! The numbers of rows that `lookup` and `update` read can be wrong, and that has to be an error. A kernel leaves out a number that is no
//! row. The numbers are kept, and checked when the device waits anyway: before the next value leaves it. So no result of a wrong number is
//! ever seen, but if no value leaves the device afterwards, nobody hears of it. The same holds for a result that the whole numbers of
//! its type do not have, such as a sum that is too large: the kernel says so in a place of its own.

mod device;
mod driver;
mod error;
mod kernel;

pub use device::Cuda;
pub use error::CudaError;
