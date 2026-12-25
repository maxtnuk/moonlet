//! Values in the memory of the host, and their cells as bytes.
//!
//! - `dense`: [`Tensor`]. `axis_lines`, `extremes` and `erf` help kernels to go through one
//! - `codec`: [`Codec`], how the cells of an element type are stored. `standard` has those of the standard element types
//! - `format`: [`Format`], the codec of one value
//! - `npy`: files

mod axis_lines;
mod codec;
mod dense;
mod erf;
mod extremes;
mod format;
pub mod npy;
mod standard;

pub use axis_lines::AxisLines;
pub(crate) use codec::Codecs;
pub use codec::{Codec, CodecError, NumPy};
pub use dense::Tensor;
pub use erf::erf;
pub use extremes::{largest, maximum, minimum};
pub use format::Format;
pub use standard::standard_codec;
