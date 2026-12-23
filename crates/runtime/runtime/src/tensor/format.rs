//! The element type of one value, with the codec for it.

use super::codec::{first_lost, Codec, CodecError, NumPy};
use super::standard::STANDARD;
use super::Tensor;
use moonlet::{DType, Type};
use std::sync::LazyLock;

/// How the cells of one value are stored: its element type with the [`Codec`] for it.
#[derive(Clone, Copy)]
pub struct Format<'a> {
    pub(super) dtype: &'a dyn DType,
    pub(super) codec: &'a dyn Codec,
    pub(super) along: Option<usize>,
}

impl<'a> Format<'a> {
    /// The format of the values of a type. `codec` is the one for its element type.
    pub fn new(ty: &'a Type, codec: &'a dyn Codec) -> Format<'a> {
        let along = ty.elem.along.as_ref().and_then(|a| ty.axes.iter().position(|x| x.name == *a));
        Format { dtype: &*ty.elem.dtype, codec, along }
    }

    /// The bytes of a value that was rounded to this format. An error if it was not: what is read back would be another value.
    pub fn encode(&self, x: &Tensor) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::with_capacity(self.size(x.shape()));
        self.encode_into(x, &mut out)?;
        Ok(out)
    }

    /// Like [`encode`](Format::encode), and appends the bytes to `out`. After an error, `out` can have a part of them.
    pub fn encode_into(&self, x: &Tensor, out: &mut Vec<u8>) -> Result<(), CodecError> {
        if self.dtype.whole_scale() {
            // the scales of a piece need not be those of the whole value
            self.check(x)?;
            return Format::f64().encode_into(x, out);
        }
        self.codec.encode_exact(x, self.along, out)?.map_or(Ok(()), |k| Err(self.lost(x, k)))
    }

    /// The value of this shape from its bytes.
    pub fn decode(&self, bytes: &[u8], shape: &[usize]) -> Result<Tensor, CodecError> {
        if self.dtype.whole_scale() { Format::f64().decode(bytes, shape) } else { self.codec.decode(bytes, shape, self.along) }
    }

    /// How many bytes [`encode`](Format::encode) gives for a value of this shape.
    pub fn size(&self, shape: &[usize]) -> usize {
        let cells = shape.iter().product::<usize>();
        if self.dtype.whole_scale() { cells * 8 } else { self.dtype.bytes(cells as u64) as usize }
    }

    /// Every number becomes the nearest one that the element type has.
    pub fn round(&self, x: Tensor) -> Result<Tensor, CodecError> {
        self.codec.round(x, self.along)
    }

    /// An error if the element type does not have all numbers of `x`. A NaN is one, whatever its bits are.
    pub fn check(&self, x: &Tensor) -> Result<(), CodecError> {
        if self.is_f64() {
            return Ok(());
        }
        first_lost(x, &self.round(x.clone())?).map_or(Ok(()), |k| Err(self.lost(x, k)))
    }

    fn lost(&self, x: &Tensor, k: usize) -> CodecError {
        cannot(x.shape(), k, x.data()[k], self.dtype.name())
    }

    pub fn numpy(&self) -> NumPy {
        self.codec.numpy()
    }

    /// The name of the element type.
    pub(crate) fn name(&self) -> &str {
        self.dtype.name()
    }

    pub(crate) fn whole_scale(&self) -> bool {
        self.dtype.whole_scale()
    }

    fn is_f64(&self) -> bool {
        *self.dtype == *Format::f64().dtype
    }
}

impl Format<'static> {
    /// The format with this name. Panics if it is not one of the standard ones, such as `bf16`.
    pub fn standard(name: &str) -> Format<'static> {
        let (dtype, codec) = STANDARD.0.iter().find(|c| c.0.name() == name).unwrap_or_else(|| panic!("{name} is not a standard element type"));
        Format { dtype: &**dtype, codec: &**codec, along: None }
    }

    pub fn f64() -> Format<'static> {
        static F64: LazyLock<Format<'static>> = LazyLock::new(|| Format::standard("f64"));
        *F64
    }
}

pub(super) fn cannot(shape: &[usize], mut k: usize, number: f64, dtype: &str) -> CodecError {
    let mut cell: Vec<_> = shape.iter().rev().map(|n| (k % n, k /= n).0).collect();
    cell.reverse();
    let shown = format!("{number:?}");
    if dtype == "i64" && number.is_finite() && number.fract() == 0.0 { CodecError::Large { cell, number: shown } } else { CodecError::Cell { cell, number: shown, dtype: dtype.to_string() } }
}
