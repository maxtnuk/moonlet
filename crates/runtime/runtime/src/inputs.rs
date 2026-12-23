//! Where a device gets its inputs from.

use crate::{block, input, loads, npy, whole_shape, Block, Error, Format, Tensor};
use moonlet::ops::Kind;
use moonlet::{Sizes, Type};
use moonlet_split::DeviceProgram;
use std::path::Path;

/// The inputs of a run.
#[derive(Clone, Copy)]
pub enum Inputs<'a> {
    /// A folder with a file `<value>.npy` for each.
    Folder(&'a Path),
    /// From memory, at least those that [`pieces`] names.
    Pieces(&'a [Piece]),
}

/// A block of an input.
#[derive(Debug, Clone)]
pub struct Piece {
    pub input: String,
    /// Where it is in the whole input.
    pub block: Block,
    pub cells: Tensor,
}

impl Inputs<'_> {
    pub(crate) fn read(&self, name: &str, whole: &[usize], block: &Block, format: &Format) -> Result<Tensor, Error> {
        match self {
            Inputs::Folder(folder) => Ok(npy::read_block(&input(folder, name), whole, block, format)?),
            Inputs::Pieces(all) => {
                let has = |p: &&Piece| p.input == name && p.block.len() == block.len() && p.block.iter().zip(block).all(|(p, b)| p.start <= b.start && b.end <= p.end);
                let p = all.iter().find(has).ok_or_else(|| Error::NotGiven { input: name.to_string() })?;
                if p.block == *block {
                    return Ok(p.cells.clone());
                }
                let within: Block = p.block.iter().zip(block).map(|(p, b)| b.start - p.start..b.end - p.start).collect();
                Ok(p.cells.block(&within))
            }
        }
    }
}

/// A block of an input that a device reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Needed {
    /// The name, as [`loads`] gives it.
    pub input: String,
    /// The type of the whole input.
    pub ty: Type,
    pub block: Block,
}

/// The blocks of its inputs that a device reads, each once. Of an input that is read in a loop this is all. `sizes` are those of the axes with an
/// upper bound.
pub fn pieces(program: &DeviceProgram, device: usize, sizes: &Sizes) -> Result<Vec<Needed>, Error> {
    let mut all: Vec<Needed> = vec![];
    for (step, input, ty) in loads(program) {
        let ty = sizes.ty(ty)?;
        let once = matches!(program.steps[step].placed.instr.op.kind(), Kind::Load { .. });
        let block = if once { block(&program.machine, &ty, program.local(device)?)? } else { whole_shape(&ty)?.into_iter().map(|n| 0..n).collect() };
        let one = Needed { input, ty, block };
        if !all.contains(&one) {
            all.push(one);
        }
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[2..4, 0..2] => Ok(vec![4.0, 5.0, 6.0, 7.0]); "all of a piece")]
    #[test_case(&[3..4, 1..2] => Ok(vec![7.0]); "a part of it")]
    #[test_case(&[1..3, 0..2] => Err("the input x was not given".to_string()); "more than the piece")]
    #[test_case(&[2..5, 0..2] => Err("the input x was not given".to_string()); "beyond its end")]
    fn from_memory(block: &[std::ops::Range<usize>]) -> Result<Vec<f64>, String> {
        let piece = |input: &str, from: f64| Piece { input: input.to_string(), block: vec![2..4, 0..2], cells: Tensor::new(vec![2, 2], (0..4).map(|k| from + k as f64).collect()) };
        let all = [piece("w", 0.0), piece("x", 4.0)];
        Inputs::Pieces(&all).read("x", &[4, 2], &block.to_vec(), &Format::f64()).map(|x| x.data().to_vec()).map_err(|e| e.to_string())
    }

    #[test_case("  chip:ld1: load x ← ext → x : {a:4/chip} f64\n  return x" => "x [2..4]"; "the piece of the device")]
    #[test_case("  chip:lp1: loop i:2 → y : {a:4} f64 ^\n    chip:ld1: load x ← ext → p : {a:4/i} f64 ^chip\n    yield p\n  return y" => "x [0..4]"; "all if a loop reads it")]
    fn what_is_needed(lines: &str) -> String {
        let p = DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n{lines}\n")).unwrap();
        pieces(&p, 1, &Sizes::default()).unwrap().into_iter().map(|n| format!("{} {:?}", n.input, n.block)).collect::<Vec<_>>().join(", ")
    }
}
