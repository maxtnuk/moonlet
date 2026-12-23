//! How the cells of an element type become bytes and come back.
//!
//! In memory, every number is an `f64` ([`Tensor`]). An instruction computes in `f64`, and its results are rounded once to their
//! element types ([`Format::round`]). So a value never has a number that its type cannot hold, and all that is stored or sent is exact.

use crate::Tensor;
use moonlet::dtype::{DTypeRef, DTypes};
use moonlet::{DType, Type};
use std::sync::LazyLock;
use thiserror::Error;

/// Why a value cannot be stored in an element type, or read.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodecError {
    #[error("the cell {cell:?} is {number}, which {dtype} cannot hold")]
    Cell { cell: Vec<usize>, number: String, dtype: String },
    #[error("the cell {cell:?} is {number}, but the runtime holds every number as an f64, which has only the whole numbers below 2⁵³")]
    Large { cell: Vec<usize>, number: String },
    #[error("{found} bytes instead of {expected} for a value of {dtype}")]
    Length { found: usize, expected: usize, dtype: String },
    #[error("there is no codec for the element type {dtype}; a device program can add it (moonlet_runtime::Kernels::add_codec)")]
    Unknown { dtype: String },
    #[error("executables know only the standard element types, not {dtype}")]
    NotBuilt { dtype: String },
    #[error("the codec for {dtype} was written for another element type of the same name")]
    Different { dtype: String },
    #[error("there is already a codec for {dtype}")]
    Twice { dtype: String },
    /// For codecs outside of this crate.
    #[error("{0}")]
    Other(String),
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
        let lost = first_lost(x, &self.round(x.clone(), along)?);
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

/// The first cell that rounding has changed.
fn first_lost(x: &Tensor, rounded: &Tensor) -> Option<usize> {
    let differs = |(a, b): (&f64, &f64)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan());
    x.data().iter().zip(rounded.data()).position(differs)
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

/// How the cells of one value are stored: its element type with the [`Codec`] for it.
#[derive(Clone, Copy)]
pub struct Format<'a> {
    dtype: &'a dyn DType,
    codec: &'a dyn Codec,
    along: Option<usize>,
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

fn cannot(shape: &[usize], mut k: usize, number: f64, dtype: &str) -> CodecError {
    let mut cell: Vec<_> = shape.iter().rev().map(|n| (k % n, k /= n).0).collect();
    cell.reverse();
    let shown = format!("{number:?}");
    if dtype == "i64" && number.is_finite() && number.fract() == 0.0 { CodecError::Large { cell, number: shown } } else { CodecError::Cell { cell, number: shown, dtype: dtype.to_string() } }
}

/// Codecs, found by the name of the element type. Each has the type that it was written for.
#[derive(Default)]
pub(crate) struct Codecs(Vec<(DTypeRef, Box<dyn Codec>)>);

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

/// The codec of one of the standard element types: `bf16`, `f16`, `f32`, `f64`, `i32` and `i64`.
pub fn standard_codec(dtype: &dyn DType) -> Result<&'static dyn Codec, CodecError> {
    STANDARD.get(dtype)
}

static STANDARD: LazyLock<Codecs> = LazyLock::new(|| {
    let known = DTypes::standard();
    let mut all = Codecs::default();
    let mut add = |name: &'static str, codec: Box<dyn Codec>| all.add(known.find(name).expect("a standard element type"), codec).expect("different names");
    add("f64", Box::new(Double));
    add("f32", Box::new(Each { name: "f32", numpy: NumPy::F4, round: |x| Some(single(x)), bytes: |x| (x as f32).to_le_bytes(), number: |b| widen(f32::from_le_bytes(b)) }));
    add("bf16", Box::new(Each { name: "bf16", numpy: NumPy::F4, round: |x| Some(BF16.round(x)), bytes: |x| BF16.bits(x).to_le_bytes(), number: |b| BF16.number(u16::from_le_bytes(b)) }));
    add("f16", Box::new(Each { name: "f16", numpy: NumPy::F2, round: |x| Some(F16.round(x)), bytes: |x| F16.bits(x).to_le_bytes(), number: |b| F16.number(u16::from_le_bytes(b)) }));
    // a double has every whole number up to 2⁵³, and larger ones only in part
    add("i32", Box::new(Each { name: "i32", numpy: NumPy::I4, round: |x| whole(x, -2147483648.0, 2147483647.0), bytes: |x| (x as i32).to_le_bytes(), number: |b| i32::from_le_bytes(b) as f64 }));
    add("i64", Box::new(Each { name: "i64", numpy: NumPy::I8, round: |x| whole(x, -EXACT, EXACT), bytes: |x| (x as i64).to_le_bytes(), number: |b| i64::from_le_bytes(b) as f64 }));
    all
});

/// The largest number that is a whole number in `f64` and that no larger one is rounded to.
const EXACT: f64 = 9007199254740991.0;

/// A whole number between two others. A fraction is not rounded: an index or a count with one is a mistake.
fn whole(x: f64, least: f64, most: f64) -> Option<f64> {
    // + 0.0 makes 0 of −0, which integers do not have
    (x.fract() == 0.0 && (least..=most).contains(&x)).then_some(x + 0.0)
}

fn single(x: f64) -> f64 {
    widen(x as f32)
}

/// Which bits a converted NaN has is not defined, so there is only one here.
fn widen(x: f32) -> f64 {
    if x.is_nan() { f64::NAN } else { x as f64 }
}

/// `f64`: nothing is rounded.
struct Double;

impl Codec for Double {
    fn encode(&self, x: &Tensor, _: Option<usize>) -> Result<Vec<u8>, CodecError> {
        Ok(x.data().iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    fn decode(&self, bytes: &[u8], shape: &[usize], _: Option<usize>) -> Result<Tensor, CodecError> {
        Ok(Tensor::new(shape.to_vec(), numbers::<8>(bytes, shape, "f64")?.iter().map(|b| f64::from_le_bytes(*b)).collect()))
    }

    fn round(&self, x: Tensor, _: Option<usize>) -> Result<Tensor, CodecError> {
        Ok(x)
    }

    fn encode_exact(&self, x: &Tensor, _: Option<usize>, out: &mut Vec<u8>) -> Result<Option<usize>, CodecError> {
        out.extend(x.data().iter().flat_map(|x| x.to_le_bytes()));
        Ok(None)
    }
}

/// Numbers of `N` bytes that are stored one by one.
struct Each<const N: usize> {
    name: &'static str,
    numpy: NumPy,
    round: fn(f64) -> Option<f64>,
    /// Of a number that is rounded.
    bytes: fn(f64) -> [u8; N],
    number: fn([u8; N]) -> f64,
}

impl<const N: usize> Codec for Each<N> {
    fn encode(&self, x: &Tensor, _: Option<usize>) -> Result<Vec<u8>, CodecError> {
        let mut bytes = Vec::with_capacity(x.data().len() * N);
        for (k, n) in x.data().iter().enumerate() {
            bytes.extend((self.bytes)((self.round)(*n).ok_or_else(|| cannot(x.shape(), k, *n, self.name))?));
        }
        Ok(bytes)
    }

    fn decode(&self, bytes: &[u8], shape: &[usize], _: Option<usize>) -> Result<Tensor, CodecError> {
        Ok(Tensor::new(shape.to_vec(), numbers::<N>(bytes, shape, self.name)?.iter().map(|b| (self.number)(*b)).collect()))
    }

    fn round(&self, mut x: Tensor, _: Option<usize>) -> Result<Tensor, CodecError> {
        // a value that is rounded already keeps its cells, which others may share
        let changes = |n: &f64| (self.round)(*n).is_none_or(|y| y.to_bits() != n.to_bits());
        let Some(first) = x.data().iter().position(changes) else { return Ok(x) };
        let shape = x.shape().to_vec();
        for (k, n) in x.data_mut().iter_mut().enumerate().skip(first) {
            *n = (self.round)(*n).ok_or_else(|| cannot(&shape, k, *n, self.name))?;
        }
        Ok(x)
    }

    fn encode_exact(&self, x: &Tensor, along: Option<usize>, out: &mut Vec<u8>) -> Result<Option<usize>, CodecError> {
        out.reserve(x.data().len() * N);
        for n in x.data() {
            match (self.round)(*n) {
                Some(y) if y.to_bits() == n.to_bits() || n.is_nan() => out.extend((self.bytes)(y)),
                // a later cell can be worse: one that cannot even be rounded is named first
                _ => return Ok(first_lost(x, &self.round(x.clone(), along)?)),
            }
        }
        Ok(None)
    }

    fn numpy(&self) -> NumPy {
        self.numpy
    }
}

fn numbers<'a, const N: usize>(bytes: &'a [u8], shape: &[usize], dtype: &str) -> Result<&'a [[u8; N]], CodecError> {
    let expected = shape.iter().product::<usize>() * N;
    if bytes.len() != expected {
        return Err(CodecError::Length { found: bytes.len(), expected, dtype: dtype.to_string() });
    }
    Ok(bytes.as_chunks().0)
}

/// A binary floating point format of 16 bits: a sign, an exponent, and a fraction of `digits` − 1 bits.
struct Small {
    /// With the leading one, which is not stored.
    digits: i32,
    /// The exponent of the smallest normal number.
    least: i32,
}

const BF16: Small = Small { digits: 8, least: -126 };
const F16: Small = Small { digits: 11, least: -14 };

impl Small {
    /// The nearest number, in one step: by way of `f32`, a number could be rounded twice, and end at the wrong one of two.
    fn round(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        // the distance of two neighbours is 2ᵘ; below the smallest normal number it stays the same
        let u = exponent(x).max(self.least) - (self.digits - 1);
        let y = (x * power(-u)).round_ties_even() * power(u);
        // the exponents are symmetric: the largest one is 1 − least
        if y.abs() >= power(2 - self.least) { f64::INFINITY.copysign(x) } else { y }
    }

    fn bits(&self, x: f64) -> u16 {
        let sign = (x.is_sign_negative() as u16) << 15;
        let fraction = self.digits - 1;
        let special = ((1 << (15 - fraction)) - 1) << fraction;
        if x.is_nan() {
            return special | 1 << (fraction - 1);
        }
        if x.is_infinite() {
            return sign | special;
        }
        let e = if x == 0.0 { self.least } else { exponent(x).max(self.least) };
        // with the leading one, which adds 1 to the exponent; a number below the normal ones has none
        let digits = (x.abs() * power(fraction - e)) as u16;
        sign | ((((e - self.least) as u16) << fraction) + digits)
    }

    fn number(&self, bits: u16) -> f64 {
        let fraction = self.digits - 1;
        let (e, f) = ((bits & 0x7fff) >> fraction, bits & ((1 << fraction) - 1));
        let size = match (e as i32, f) {
            (e, f) if e == (1 << (15 - fraction)) - 1 => if f == 0 { f64::INFINITY } else { return f64::NAN },
            (0, f) => f as f64 * power(self.least - fraction),
            (e, f) => (f + (1 << fraction)) as f64 * power(e - 1 + self.least - fraction),
        };
        if bits >> 15 == 1 { -size } else { size }
    }
}

/// `e` with 2ᵉ ≤ |x| < 2ᵉ⁺¹. For the tiny numbers that `f64` has with fewer digits, it is −1023.
fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// 2ᵉ for the exponents of normal numbers.
fn power(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::dtype::Precision;
    use test_case::test_case;

    /// All 65536 patterns: to read and to store again gives the same bits, except that there is one NaN.
    #[test]
    fn every_number_of_16_bits_survives() {
        for (small, name) in [(BF16, "bf16"), (F16, "f16")] {
            for bits in 0..=u16::MAX {
                let x = small.number(bits);
                assert_eq!(small.round(x).to_bits(), x.to_bits(), "{name} {bits:#x}");
                assert!(small.bits(x) == bits || x.is_nan() && small.number(small.bits(x)).is_nan(), "{name} {bits:#x}: {x} {:#x}", small.bits(x));
            }
        }
        // an f32 with a fraction of 7 bits
        assert!((0..=u16::MAX).all(|b| BF16.number(b).to_bits() == widen(f32::from_bits((b as u32) << 16)).to_bits()));
    }

    /// Between two neighbours, the middle goes to the even one, and the numbers next to the middle to the nearer one.
    #[test]
    fn halves_go_to_the_even_neighbour() {
        for (small, name) in [(BF16, "bf16"), (F16, "f16")] {
            let infinite = small.bits(f64::INFINITY);
            for bits in 0..infinite - 1 {
                let (a, b) = (small.number(bits), small.number(bits + 1));
                let middle = (a + b) / 2.0;
                let even = if bits % 2 == 0 { a } else { b };
                assert_eq!((small.round(middle), small.round(-middle)), (even, -even), "{name} {bits:#x}");
                assert_eq!((small.round(middle.next_down()), small.round(middle.next_up())), (a, b), "{name} {bits:#x}");
            }
            // where the next number would be, everything is infinite, and from the middle on
            let largest = small.number(infinite - 1);
            let limit = largest + (largest - small.number(infinite - 2)) / 2.0;
            assert_eq!((small.round(limit.next_down()), small.round(limit), small.round(-1e308)), (largest, f64::INFINITY, -f64::INFINITY), "{name}");
        }
    }

    /// Just above the middle of two neighbours, but so little that `f32` does not see it.
    #[test]
    fn a_number_is_not_rounded_twice() {
        for (f, digits) in [("bf16", 8), ("f16", 11)] {
            let x = 1.0 + 2f64.powi(-digits) + 2f64.powi(-40);
            // both ways to a stored number
            let round = |x| Format::standard(f).round(Tensor::full(vec![1], x)).unwrap().data()[0];
            let store = |x| Format::standard(f).codec.encode(&Tensor::full(vec![1], x), None).unwrap();
            let next = 1.0 + 2f64.powi(1 - digits);
            assert_eq!((round(x), store(x)), (next, store(next)), "{f}");
            assert_eq!(round(x as f32 as f64), 1.0, "{f} by way of f32");
        }
    }

    #[test]
    fn zeros_and_tiny_numbers_keep_their_sign() {
        for f in ["bf16", "f16", "f32"] {
            let y = Format::standard(f).round(Tensor::new(vec![5], vec![-0.0, 0.0, -1e-320, 1e-320, f64::NAN])).unwrap();
            assert_eq!(y.data()[..4].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [1 << 63, 0, 1 << 63, 0], "{f}");
            assert_eq!(y.data()[4].to_bits(), f64::NAN.to_bits(), "{f}");
        }
    }

    #[test]
    fn whole_numbers_are_not_rounded() {
        let round = |f, x| Format::standard(f).round(Tensor::new(vec![1, 2], vec![0.0, x]));
        assert!(round("i32", -0.0).unwrap().data()[1].is_sign_positive());
        assert_eq!(round("i32", -2147483648.0).unwrap().data()[1], -2147483648.0);
        assert_eq!(round("i64", EXACT).unwrap().data()[1], EXACT);
        for (f, x) in [("i32", 2.5), ("i32", 2147483648.0), ("i32", f64::NAN), ("i64", f64::INFINITY)] {
            assert_eq!(round(f, x).unwrap_err().to_string(), format!("the cell [0, 1] is {x:?}, which {f} cannot hold"));
        }
        assert!(round("i64", EXACT + 1.0).unwrap_err().to_string().contains("only the whole numbers below 2⁵³"));
    }

    #[test]
    fn bytes_come_back_and_nothing_else_is_stored() {
        for f in ["f64", "f32", "bf16", "f16", "i32", "i64"].map(Format::standard) {
            let x = Tensor::new(vec![2, 2], vec![1.0, -3.0, 0.0, 96.0]);
            let b = f.encode(&x).unwrap();
            assert_eq!(b.len(), f.size(&[2, 2]));
            assert!(f.decode(&b, &[2, 2]).unwrap().same_bits(&x));
            assert!(matches!(f.decode(&b[1..], &[2, 2]), Err(CodecError::Length { .. })));
        }
        let e = Format::standard("f32").encode(&Tensor::full(vec![1], 0.1)).unwrap_err();
        assert_eq!(e.to_string(), "the cell [0] is 0.1, which f32 cannot hold");
    }

    /// What `encode_exact` gives without an implementation of its own, for the same codec.
    struct Plain<'a>(&'a dyn Codec);

    impl Codec for Plain<'_> {
        fn encode(&self, x: &Tensor, along: Option<usize>) -> Result<Vec<u8>, CodecError> {
            self.0.encode(x, along)
        }
        fn decode(&self, bytes: &[u8], shape: &[usize], along: Option<usize>) -> Result<Tensor, CodecError> {
            self.0.decode(bytes, shape, along)
        }
        fn round(&self, x: Tensor, along: Option<usize>) -> Result<Tensor, CodecError> {
            self.0.round(x, along)
        }
    }

    /// Every number of 16 bits, the numbers next to it, and what is between two of them: in one go, the same bytes are made and the
    /// same are refused.
    #[test_case("bf16", &BF16; "bf16")]
    #[test_case("f16", &F16; "f16")]
    fn to_check_and_to_encode_in_one_go(name: &str, small: &Small) {
        let f = Format::standard(name);
        let both = |x: f64| {
            let x = Tensor::full(vec![1], x);
            let (mut one, mut two) = (vec![], vec![]);
            let lost = f.codec.encode_exact(&x, None, &mut one).unwrap();
            assert_eq!(lost, Plain(f.codec).encode_exact(&x, None, &mut two).unwrap(), "{x:?}");
            assert!(lost.is_some() || one == two, "{x:?}: {one:?} {two:?}");
            lost.is_none()
        };
        for bits in 0..=u16::MAX {
            let x = small.number(bits);
            assert!(both(x), "{bits:#x}");
            assert!(!both(x.next_up()) || !x.is_finite(), "{bits:#x}");
            assert!(!both(x.next_down()) || !x.is_finite(), "{bits:#x}");
            both((x + small.number(bits.wrapping_add(1))) / 2.0);
        }
        // a NaN with other bits than the one that rounding gives
        assert!(both(-f64::NAN));
    }

    /// Which cell an error names: the first that cannot be rounded, and only without one the first that rounding changes.
    #[test_case("i32", &[1.0, -0.0, 2.0, 0.5] => "the cell [1, 1] is 0.5, which i32 cannot hold"; "a fraction after a zero with a sign")]
    #[test_case("i32", &[1.0, -0.0, 2.0, -0.0] => "the cell [0, 1] is -0.0, which i32 cannot hold"; "a zero with a sign")]
    #[test_case("bf16", &[1.0, f64::NAN, 257.0, 0.1] => "the cell [1, 0] is 257.0, which bf16 cannot hold"; "two that are changed")]
    #[test_case("i64", &[0.0, 0.0, 0.0, 9007199254740992.0] => "the cell [1, 1] is 9007199254740992.0, but the runtime holds every number as an f64, which has only the whole numbers below 2⁵³"; "too large")]
    fn the_cell_that_is_named(name: &str, x: &[f64]) -> String {
        let (f, x) = (Format::standard(name), Tensor::new(vec![2, 2], x.to_vec()));
        let e = f.encode(&x).unwrap_err();
        assert_eq!(f.check(&x), Err(e.clone()));
        e.to_string()
    }

    /// A type whose cells share one scale. A piece has another one than the whole value, so its bytes are those of the numbers.
    #[test]
    fn a_piece_of_a_value_with_one_scale() {
        #[derive(Debug, Clone, Copy)]
        struct Scaled;
        impl DType for Scaled {
            fn name(&self) -> &str {
                "scaled"
            }
            fn bytes(&self, cells: u64) -> u64 {
                cells
            }
            fn adds(&self) -> bool {
                false
            }
            fn precision(&self) -> Precision {
                Precision::Digits(3)
            }
            fn whole_scale(&self) -> bool {
                true
            }
        }
        let f = Format { dtype: &Scaled, codec: Format::standard("i32").codec, along: None };
        assert_eq!(f.encode(&Tensor::full(vec![1], 3.0)).unwrap(), 3f64.to_le_bytes());
        assert_eq!(f.encode(&Tensor::full(vec![1], 0.5)).unwrap_err().to_string(), "the cell [0] is 0.5, which i32 cannot hold");
    }

    #[test]
    fn bytes_are_appended() {
        let mut out = vec![9];
        Format::standard("f32").encode_into(&Tensor::full(vec![1], 1.0), &mut out).unwrap();
        Format::f64().encode_into(&Tensor::full(vec![1], -2.0), &mut out).unwrap();
        assert_eq!(out, [9, 0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0xc0]);
    }
}
