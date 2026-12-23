//! Where a device gets its inputs from.

use super::{block, whole_shape, Block};
use crate::execute::Round;
use crate::{npy, Error, Format, Tensor};
use moonlet::ops::Kind;
use moonlet::{Instr, Sizes, Type, ValueName};
use moonlet_split::DeviceProgram;
use std::path::{Path, PathBuf};

/// The inputs of a run.
#[derive(Clone, Copy)]
pub enum Inputs<'a> {
    /// A folder with a file `<value>.npy` for each.
    Folder(&'a Path),
    /// From memory, at least those that [`Needed::of`] names, with their cells.
    Pieces(&'a [(Needed, Tensor)]),
}

impl Inputs<'_> {
    /// The file of an input.
    pub fn file(folder: &Path, value: &str) -> PathBuf {
        folder.join(format!("{value}.npy"))
    }

    /// Checks that a folder has a file `<value>.npy` of the given shape for every value. The error lists all that are wrong.
    pub fn check<'a>(folder: &Path, loads: impl Iterator<Item = (&'a str, &'a [usize])>) -> Result<(), Error> {
        let wrong: Vec<_> = loads.filter_map(|(value, shape)| npy::check(&Inputs::file(folder, value), shape).err()).collect();
        if wrong.is_empty() { Ok(()) } else { Err(Error::Inputs { wrong }) }
    }

    pub(crate) fn read(&self, name: &str, whole: &[usize], block: &Block, format: &Format) -> Result<Tensor, Error> {
        match self {
            Inputs::Folder(folder) => Ok(npy::read_block(&Inputs::file(folder, name), whole, block, format)?),
            Inputs::Pieces(all) => {
                let has = |(p, _): &&(Needed, Tensor)| p.input == name && p.block.len() == block.len() && p.block.iter().zip(block).all(|(p, b)| p.start <= b.start && b.end <= p.end);
                let (p, cells) = all.iter().find(has).ok_or_else(|| Error::NotGiven { input: name.to_string() })?;
                if p.block == *block {
                    return Ok(cells.clone());
                }
                let within: Block = p.block.iter().zip(block).map(|(p, b)| b.start - p.start..b.end - p.start).collect();
                Ok(cells.block(&within))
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

impl Needed {
    /// The blocks of its inputs that a device reads, each once. Of an input that is read in a loop this is all. `sizes` are those of the axes with an
    /// upper bound.
    pub fn of(program: &DeviceProgram, device: usize, sizes: &Sizes) -> Result<Vec<Needed>, Error> {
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
}

/// The inputs that a program reads: the place of the `load` in its steps, the name of the input (see [`input_name`]), and the type. A `load` in a
/// loop has the place of the loop, and is there once for every input that its rounds read.
pub fn loads(program: &DeviceProgram) -> Vec<(usize, String, &Type)> {
    fn add<'a>(i: &'a Instr, rounds: &[Round<'a>], found: &mut Vec<(ValueName, &'a Type)>) {
        match i.op.kind() {
            Kind::Load { source: v, .. } => {
                let v = Round::source(v, rounds);
                if !found.iter().any(|f| f.0 == v) {
                    found.push((v, &i.out.ty));
                }
            }
            Kind::Loop { rounds: r, .. } => {
                for number in r.first..r.first + r.count {
                    let rounds = [rounds, &[Round { line: &i.id, name: &r.name, number }]].concat();
                    i.bodies.iter().flat_map(|b| &b.lines).for_each(|p| add(&p.instr, &rounds, found));
                }
            }
            _ => {}
        }
    }
    let mut all = vec![];
    for (k, s) in program.steps.iter().enumerate() {
        let mut found = vec![];
        if s.placed.every().iter().any(|p| matches!(p.instr.op.kind(), Kind::Load { .. })) {
            add(&s.placed.instr, &[], &mut found);
        }
        all.extend(found.into_iter().map(|(v, ty)| (k, input_name(program, &v), ty)));
    }
    all
}

/// The name of an input as a file without its ending: `W`, or `train/W` in a program with the name `train`. So the inputs of a
/// named program are in a folder of their own.
pub fn input_name(program: &DeviceProgram, source: &ValueName) -> String {
    program.section.as_ref().map_or(source.to_string(), |name| format!("{name}/{source}"))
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
        let piece = |input: &str, from: f64| (Needed { input: input.to_string(), ty: "{a:4, b:2} f64 ^".parse().unwrap(), block: vec![2..4, 0..2] }, Tensor::new(vec![2, 2], (0..4).map(|k| from + k as f64).collect()));
        let all = [piece("w", 0.0), piece("x", 4.0)];
        Inputs::Pieces(&all).read("x", &[4, 2], &block.to_vec(), &Format::f64()).map(|x| x.data().to_vec()).map_err(|e| e.to_string())
    }

    #[test_case("  chip:ld1: load x ← ext → x : {a:4/chip} f64\n  return x" => "x [2..4]"; "the piece of the device")]
    #[test_case("  chip:lp1: loop i:2 → y : {a:4} f64 ^\n    chip:ld1: load x ← ext → p : {a:4/i} f64 ^chip\n    yield p\n  return y" => "x [0..4]"; "all if a loop reads it")]
    fn what_is_needed(lines: &str) -> String {
        let p = DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n{lines}\n")).unwrap();
        Needed::of(&p, 1, &Sizes::default()).unwrap().into_iter().map(|n| format!("{} {:?}", n.input, n.block)).collect::<Vec<_>>().join(", ")
    }
}
