//! `nvfp4`, an element type that Moonlet does not have. No crate of Moonlet is changed for it.
//!
//! ```text
//! chip:ld1: load W ← ext → W : {hidden:64, ffn:128/chip} nvfp4(hidden)
//! ```
//!
//! A cell has 4 bits. It is `cell × scale of its block × scale of the value`:
//!
//! | What | Format | For | Numbers |
//! |---|---|---|---|
//! | cell | E2M1 | 1 cell | 0, 0.5, 1, 1.5, 2, 3, 4, 6, and the same below 0 |
//! | scale of a block | E4M3 | 16 neighbours along the axis in the brackets | from 2⁻⁹ to 448 |
//! | scale of the value | FP32 | all cells | |
//!
//! Sources, read in December 2026:
//!
//! - The layout, and how the scales are chosen: [Transformer Engine, NVFP4](https://nvidia.github.io/TransformerEngine/features/low_precision_training/nvfp4/nvfp4.html),
//!   and [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149), appendix B.
//! - The numbers of E2M1 and E4M3: [OCP Microscaling Formats 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), tables 2 and 5.
//!
//! What this example decides itself:
//!
//! - A block that some scale stores without any loss keeps its numbers. The rule of the paper alone would change a block again, if its
//!   scale is so small that E4M3 has only few digits for it. A stored value must stay the same when it is stored again.
//! - The scale of the value is at least the smallest normal number of FP32, for the same reason.
//! - The order of the bytes: the scale of the value, and then for each block its scale and its cells, two in a byte.
//! - Quotients are computed in `f64`. Hardware computes them in FP32, so a cell halfway between two numbers can go to the other one.
//!
//! [`DType`] is what everything that reads a system asks, and [`Codec`] is what a device needs.

use moonlet::dtype::Precision;
use moonlet::ops::Instructions;
use moonlet::DType;
use moonlet_runtime::{AxisLines, Codec, CodecError, Kernels, Tensor};

/// The cells that share a scale.
pub const BLOCK: usize = 16;
/// The numbers of E2M1 without a sign. The place of a number is its code.
const CELLS: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// The largest numbers of a cell and of the scale of a block.
const LARGEST: (f64, f64) = (6.0, 448.0);
/// The bytes of a block: its scale, and 4 bits for each cell.
const BYTES: usize = 1 + BLOCK / 2;
/// The bytes of the scale of the value.
const HEAD: usize = 4;

#[derive(Debug, Clone, Copy)]
pub struct Nvfp4;

impl DType for Nvfp4 {
    fn name(&self) -> &str {
        "nvfp4"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / BLOCK as u64 * BYTES as u64 + HEAD as u64
    }

    fn block_size(&self) -> usize {
        BLOCK
    }

    /// The sum of two cells has no place in the blocks of either.
    fn supports_addition(&self) -> bool {
        false
    }

    fn has_single_scale(&self) -> bool {
        true
    }

    /// The largest cell of a block is as exact as its scale, and E4M3 has 4 digits.
    fn precision(&self) -> Precision {
        Precision::Digits(4)
    }
}

/// The number of a code of E4M3. `code` is below 127.
fn e4m3(code: u8) -> f64 {
    let (exponent, digits) = (code as i32 >> 3, (code & 7) as f64);
    if exponent == 0 { digits * 2f64.powi(-9) } else { (8.0 + digits) * 2f64.powi(exponent - 10) }
}

/// The code of the nearest number. `x` is not below 0. Of two numbers that are equally near, the even code.
fn nearest(x: f64, codes: std::ops::Range<u8>, number: impl Fn(u8) -> f64) -> u8 {
    let far = |code: u8| (number(code) - x).abs();
    codes.min_by(|a, b| far(*a).total_cmp(&far(*b)).then((a % 2).cmp(&(b % 2)))).expect("there are codes")
}

/// The scale of the value, from its largest cell without its sign.
fn scale(largest: f64) -> f32 {
    ((largest / (LARGEST.0 * LARGEST.1)) as f32).max(f32::MIN_POSITIVE)
}

/// The codes of a block. `scale` is that of all its cells.
fn cells(x: &[f64; BLOCK], scale: f64) -> [u8; BLOCK] {
    x.map(|x| {
        let code = if scale == 0.0 { 0 } else { nearest(x.abs() / scale, 0..8, |c| CELLS[c as usize]) };
        code | (x.is_sign_negative() as u8) << 3
    })
}

fn number(code: u8, scale: f64) -> f64 {
    let x = CELLS[(code & 7) as usize] * scale;
    if code & 8 == 0 { x } else { -x }
}

/// The scale and the cells of a block. 16 times 1 is not `6 · ⅙`, which E4M3 cannot hold, but `4 · ¼`, which loses nothing.
fn block(x: &[f64; BLOCK], whole: f64) -> (u8, [u8; BLOCK]) {
    let with = |code: u8| (code, cells(x, e4m3(code) * whole));
    let exact = |(code, cells): &(u8, [u8; BLOCK])| x.iter().zip(cells).all(|(x, c)| number(*c, e4m3(*code) * whole) == *x);
    let largest = x.iter().fold(0.0, |a: f64, x| a.max(x.abs()));
    let first = with(nearest(largest / LARGEST.0 / whole, 0..127, e4m3));
    if exact(&first) {
        return first;
    }
    // the largest cell need not be a 6, if another scale loses nothing
    let others = CELLS[1..].iter().rev().map(|c| with(nearest(largest / c / whole, 0..127, e4m3)));
    others.into_iter().find(exact).unwrap_or(first)
}

fn blocks(shape: &[usize], along: Option<usize>) -> Result<impl Iterator<Item = [usize; BLOCK]> + use<>, CodecError> {
    let along = along.filter(|a| shape.get(*a).is_some_and(|n| n.is_multiple_of(BLOCK)));
    let along = along.ok_or_else(|| CodecError::Other(format!("`nvfp4` needs an axis whose entries make blocks of {BLOCK}, but the shape is {shape:?}")))?;
    let lines = AxisLines::new(shape, along);
    Ok(lines.starts().flat_map(move |first| (0..lines.length / BLOCK).map(move |b| std::array::from_fn(|k| first + (b * BLOCK + k) * lines.step))))
}

impl Codec for Nvfp4 {
    fn encode(&self, x: &Tensor, along: Option<usize>) -> Result<Vec<u8>, CodecError> {
        let largest = x.data().iter().fold(0.0, |a: f64, x| a.max(x.abs()));
        // there is no NaN and no infinity
        let cannot = |k: usize| {
            let mut rest = k;
            let mut cell: Vec<usize> = x.shape().iter().rev().map(|n| (rest % n, rest /= n).0).collect();
            cell.reverse();
            CodecError::Cell { cell, number: format!("{:?}", x.data()[k]), dtype: self.name().to_string() }
        };
        if let Some(k) = x.data().iter().position(|v| !v.is_finite() || !scale(v.abs()).is_finite()) {
            return Err(cannot(k));
        }
        let whole = scale(largest);
        let mut out = whole.to_le_bytes().to_vec();
        for places in blocks(x.shape(), along)? {
            let (scale, cells) = block(&places.map(|k| x.data()[k]), whole as f64);
            out.push(scale);
            out.extend(cells.chunks(2).map(|c| c[0] | c[1] << 4));
        }
        Ok(out)
    }

    fn decode(&self, bytes: &[u8], shape: &[usize], along: Option<usize>) -> Result<Tensor, CodecError> {
        let (cells, places) = (shape.iter().product::<usize>(), blocks(shape, along)?);
        let expected = self.bytes(cells as u64) as usize;
        if bytes.len() != expected {
            return Err(CodecError::Length { found: bytes.len(), expected, dtype: self.name().to_string() });
        }
        let (head, rest) = bytes.split_at(HEAD);
        let whole = f32::from_le_bytes(head.try_into().expect("4 bytes")) as f64;
        let mut out = vec![0.0; cells];
        for (places, bytes) in places.zip(rest.as_chunks::<BYTES>().0) {
            let scale = e4m3(bytes[0]) * whole;
            for (k, place) in places.into_iter().enumerate() {
                out[place] = number(bytes[1 + k / 2] >> (k % 2 * 4) & 15, scale);
            }
        }
        Ok(Tensor::new(shape.to_vec(), out))
    }
}

/// The standard instructions with the element type `nvfp4`, for everything that reads a model or a system.
pub fn instructions() -> Instructions {
    let mut all = Instructions::standard();
    all.dtypes_mut().add(Nvfp4).expect("the name is free");
    all
}

/// The CPU backend, which can also store `nvfp4`.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_codec(Nvfp4, Nvfp4).expect("a new name");
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_that_loses_nothing_is_better_than_one_with_a_6() {
        let (scale, cells) = block(&[1.0; BLOCK], 1.0);
        assert_eq!((e4m3(scale), cells), (0.25, [6; BLOCK]));
        assert_eq!(number(cells[0], e4m3(scale)), 1.0);
    }
}
