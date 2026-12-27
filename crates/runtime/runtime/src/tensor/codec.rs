//! How the cells of an element type become bytes and come back.
//!
//! In memory, every number is an `f64` ([`Tensor`]). An instruction computes in `f64`, and its results are rounded once to their
//! element types ([`Format::round`]). So a value never has a number that its type cannot hold, and all that is stored or sent is exact.

use super::format::Format;
use super::Tensor;
use moonlet::dtype::DTypeRef;
use moonlet::DType;
use thiserror::Error;

/// Why a value cannot be stored in an element type, or read.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodecError {
    #[error("the cell {cell:?} is {number}, which `{dtype}` cannot hold")]
    Cell { cell: Vec<usize>, number: String, dtype: String },
    #[error("the cell {cell:?} is {number}, but the runtime holds every number as an `f64`, which has only the whole numbers below 2⁵³")]
    Large { cell: Vec<usize>, number: String },
    #[error("{found} bytes instead of {expected} for a value of `{dtype}`")]
    Length { found: usize, expected: usize, dtype: String },
    #[error("there is no codec for the element type `{dtype}`; a device program can add it (moonlet_runtime::Kernels::add_codec)")]
    Unknown { dtype: String },
    #[error("executables know only the standard element types, not `{dtype}`")]
    NotBuilt { dtype: String },
    #[error("the codec for `{dtype}` was written for another element type of the same name")]
    Different { dtype: String },
    #[error("there is already a codec for `{dtype}`")]
    Twice { dtype: String },
    /// For codecs outside of this crate.
    #[error("{0}")]
    Other(String),
}

impl CodecError {
    /// The cell `k` of a value, in row-major order, has a number that the element type does not have.
    pub(super) fn cannot(shape: &[usize], mut k: usize, number: f64, dtype: &str) -> CodecError {
        let mut cell: Vec<_> = shape.iter().rev().map(|n| (k % n, k /= n).0).collect();
        cell.reverse();
        let shown = format!("{number:?}");
        if dtype == "i64" && number.is_finite() && number.fract() == 0.0 { CodecError::Large { cell, number: shown } } else { CodecError::Cell { cell, number: shown, dtype: dtype.to_string() } }
    }
}

/// How the cells of one [`DType`] are stored. `along` is the position of the axis whose cells share a scale, `None` if they do not.
///
/// To store what [`decode`](Codec::decode) gave must change nothing: every device that rounds a value again has to keep the same bits.
/// A value with padding needs a type that has 0, exactly.
pub trait Codec: Send + Sync {
    /// The bytes of a value. Every number becomes the nearest one that the type has; of two that are equally near, the one with
    /// an even last digit. An error if there is none, such as a number that is too large for an integer.
    fn encode(&self, x: &Tensor, along: Option<usize>) -> Result<Vec<u8>, CodecError>;

    /// The value of this shape that has these bytes.
    fn decode(&self, bytes: &[u8], shape: &[usize], along: Option<usize>) -> Result<Tensor, CodecError>;

    /// What is left of a value when it is stored: the same as to encode and decode it, but it can be faster.
    fn round(&self, x: Tensor, along: Option<usize>) -> Result<Tensor, CodecError> {
        self.decode(&self.encode(&x, along)?, x.shape(), along)
    }

    /// Appends to `out` the bytes that [`encode`](Codec::encode) gives, if the type has every number of the value. If not, returns the place in
    /// [`Tensor::data`] of a cell whose number it does not have, and what was appended is of no use. A NaN is one, whatever its bits are.
    ///
    /// Without another implementation this rounds the value, compares and encodes it. It can be faster to do all that in one go.
    fn encode_exact(&self, x: &Tensor, along: Option<usize>, out: &mut Vec<u8>) -> Result<Option<usize>, CodecError> {
        let lost = x.first_lost(&self.round(x.clone(), along)?);
        if lost.is_none() {
            out.extend(self.encode(x, along)?);
        }
        Ok(lost)
    }

    /// How values are written to files: the smallest type of NumPy that holds every number of this one.
    fn numpy(&self) -> NumPy {
        NumPy::F8
    }
}

impl Tensor {
    /// The first cell that rounding has changed.
    pub(super) fn first_lost(&self, rounded: &Tensor) -> Option<usize> {
        let differs = |(a, b): (&f64, &f64)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan());
        self.data().iter().zip(rounded.data()).position(differs)
    }
}

/// An element type of NumPy that files can have. All are little-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumPy {
    F2,
    F4,
    F8,
    I4,
    I8,
}

impl NumPy {
    pub(crate) const ALL: [NumPy; 5] = [NumPy::F2, NumPy::F4, NumPy::F8, NumPy::I4, NumPy::I8];

    /// The name in the header of a file.
    pub fn descr(self) -> &'static str {
        match self {
            NumPy::F2 => "<f2",
            NumPy::F4 => "<f4",
            NumPy::F8 => "<f8",
            NumPy::I4 => "<i4",
            NumPy::I8 => "<i8",
        }
    }

    /// The name in Python: `np.float32`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            NumPy::F2 => "float16",
            NumPy::F4 => "float32",
            NumPy::F8 => "float64",
            NumPy::I4 => "int32",
            NumPy::I8 => "int64",
        }
    }

    /// The element type with the same numbers.
    pub(crate) fn format(self) -> Format<'static> {
        Format::standard(match self {
            NumPy::F2 => "f16",
            NumPy::F4 => "f32",
            NumPy::F8 => "f64",
            NumPy::I4 => "i32",
            NumPy::I8 => "i64",
        })
    }
}

/// Codecs, found by the name of the element type. Each has the type that it was written for.
#[derive(Default)]
pub(crate) struct Codecs(pub(super) Vec<(DTypeRef, Box<dyn Codec>)>);

impl Codecs {
    pub fn add(&mut self, dtype: DTypeRef, codec: Box<dyn Codec>) -> Result<(), CodecError> {
        if self.0.iter().any(|c| c.0.name() == dtype.name()) {
            return Err(CodecError::Twice { dtype: dtype.name().to_string() });
        }
        self.0.push((dtype, codec));
        Ok(())
    }

    pub fn get(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        let name = || dtype.name().to_string();
        let (of, codec) = self.0.iter().find(|c| c.0.name() == dtype.name()).ok_or_else(|| CodecError::Unknown { dtype: name() })?;
        if **of == *dtype { Ok(&**codec) } else { Err(CodecError::Different { dtype: name() }) }
    }
}
