//! Where a device gets its inputs from.

use super::{block, whole_shape, Block};
use crate::{npy, Error, Format, NpyError, Tensor};
use moonlet::ops::Kind;
use moonlet::{at_entry, Sizes, Type};
use moonlet_split::{DeviceProgram, Reads};
use std::path::{Path, PathBuf};

/// The inputs of a run.
#[derive(Clone, Copy)]
pub enum Inputs<'a> {
    /// A folder with a file `<value>.npy` for each.
    Folder(&'a Path),
    /// From memory, at least those that [`Needed::of`] names, with their cells.
    Pieces(&'a [(Needed, Tensor)]),
}

/// The shape that an input can have besides its own: that with the padding which the program gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Padded {
    pub shape: Vec<usize>,
    /// Only padding in this block is looked at. A device that reads a piece leaves the rest to the others, or it would read more than its piece.
    pub own: Block,
}

impl Padded {
    /// For a reader that looks at all of the padding.
    pub fn all(shape: Vec<usize>) -> Padded {
        Padded { own: shape.iter().map(|n| 0..*n).collect(), shape }
    }

    /// `own` is the block of the device if the `load` itself has the padding. If later lines add it, the device loads everything.
    pub(crate) fn of(program: &DeviceProgram, r: &Reads, own: impl FnOnce() -> Result<Block, Error>) -> Result<Option<Padded>, Error> {
        let Some(ty) = program.padded_input(r) else { return Ok(None) };
        let all = Padded::all(whole_shape(&ty)?);
        Ok(Some(if ty == r.ty { Padded { own: own()?, ..all } } else { all }))
    }
}

impl Inputs<'_> {
    /// `<value>.npy` in the folder.
    pub fn file(folder: &Path, value: &str) -> PathBuf {
        folder.join(format!("{value}.npy"))
    }

    /// The shape of the file `<value>.npy` in a folder: that of the input, or `padded`. So a result
    /// with padding can be the next input. An error for any other shape, and if the padding is not 0.
    pub fn shape(folder: &Path, value: &str, whole: &[usize], padded: Option<&Padded>, format: &Format) -> Result<Vec<usize>, NpyError> {
        let file = Inputs::file(folder, value);
        match padded {
            Some(p) if npy::is_padded(&file, whole, &p.shape, &p.own, format)? => Ok(p.shape.clone()),
            _ => npy::check(&file, whole).map(|()| whole.to_vec()),
        }
    }

    /// Lists all inputs that are wrong in one error.
    pub fn check(shapes: impl Iterator<Item = Result<Vec<usize>, NpyError>>) -> Result<(), Error> {
        let wrong: Vec<_> = shapes.filter_map(|s| s.err()).collect();
        if wrong.is_empty() { Ok(()) } else { Err(Error::Inputs { wrong }) }
    }

    /// The cells of `block`. Those after the end of the `whole` input are padding: nothing is read for them, and they are 0. `padded`: see [`Inputs::shape`].
    ///
    /// ```text
    /// 49 rows, block 25..50   reads the rows 25..49, and adds one of zeros
    /// 49 rows, block 49..56   reads nothing
    /// ```
    pub fn read(&self, name: &str, (whole, padded): (&[usize], Option<&Padded>), block: &Block, format: &Format) -> Result<Tensor, Error> {
        let there = within(block, whole);
        let x = self.cells(name, (whole, padded), &there, format)?;
        if there == *block {
            return Ok(x);
        }
        let mut all = Tensor::full(block.iter().map(|r| r.len()).collect(), 0.0);
        all.put(&vec![0; block.len()], &x);
        Ok(all)
    }

    fn cells(&self, name: &str, (whole, padded): (&[usize], Option<&Padded>), block: &Block, format: &Format) -> Result<Tensor, Error> {
        match self {
            Inputs::Folder(folder) => Ok(npy::read_block(&Inputs::file(folder, name), &Inputs::shape(folder, name, whole, padded, format)?, block, format)?),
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

/// The part of a block that a value of this shape has.
fn within(block: &Block, shape: &[usize]) -> Block {
    block.iter().zip(shape).map(|(r, n)| r.start.min(*n)..r.end.min(*n)).collect()
}

/// A block of an input that a device reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Needed {
    /// The name, as [`DeviceProgram::loads`] gives it.
    pub input: String,
    /// The type of the whole input.
    pub ty: Type,
    /// Without the cells that are padding, so it is empty if the device has only these.
    pub block: Block,
}

impl Needed {
    /// The blocks of its inputs that a device reads, each once. Of an input that is read in a loop this is all, or all of an entry. `sizes` are those of the axes with an
    /// upper bound.
    pub fn of(program: &DeviceProgram, device: usize, sizes: &Sizes) -> Result<Vec<Needed>, Error> {
        let mut all: Vec<Needed> = vec![];
        for r in program.loads() {
            let ty = sizes.ty(&r.ty)?;
            let once = matches!(program.steps[r.step].placed.instr.op.kind(), Kind::Load { .. });
            let whole = whole_shape(&ty.without_padding())?;
            let own = if once { within(&block(&program.machine, &ty, program.local(device)?)?, &whole) } else { whole.into_iter().map(|n| 0..n).collect() };
            let one = Needed { input: r.input, ty, block: at_entry(own, &r.entry) };
            if !all.contains(&one) {
                all.push(one);
            }
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[2..4, 0..2] => Ok(vec![4.0, 5.0, 6.0, 7.0]); "all of a piece")]
    #[test_case(&[3..4, 1..2] => Ok(vec![7.0]); "a part of it")]
    #[test_case(&[1..3, 0..2] => Err("the input `x` was not given".to_string()); "more than the piece")]
    #[test_case(&[2..5, 0..2] => Ok(vec![4.0, 5.0, 6.0, 7.0, 0.0, 0.0]); "with padding after the end")]
    #[test_case(&[4..6, 0..2] => Ok(vec![0.0; 4]); "nothing but padding")]
    #[test_case(&[1..5, 0..2] => Err("the input `x` was not given".to_string()); "more than the piece, and padding")]
    fn from_memory(block: &[std::ops::Range<usize>]) -> Result<Vec<f64>, String> {
        let piece = |input: &str, from: f64| (Needed { input: input.to_string(), ty: "{a:4, b:2} f64 ^".parse().unwrap(), block: vec![2..4, 0..2] }, Tensor::new(vec![2, 2], (0..4).map(|k| from + k as f64).collect()));
        let all = [piece("w", 0.0), piece("x", 4.0)];
        Inputs::Pieces(&all).read("x", (&[4, 2], None), &block.to_vec(), &Format::f64()).map(|x| x.data().to_vec()).map_err(|e| e.to_string())
    }

    /// Every device looks only at the padding of its own piece, and none is left out.
    #[test_case("{a:3▹4/node, b:5▹6/chip} f64", [4, 6]; "of two axes")]
    #[test_case("{a:3▹4/(node·chip), b:5} f64", [4, 5]; "a device with nothing else")]
    #[test_case("{a:3▹4/node, b:5} f64 ^chip", [4, 5]; "of two devices")]
    fn padding_that_is_not_0(ty: &str, shape: [usize; 2]) {
        let p = DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels node × 2, chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {ty}\n  return x\n")).unwrap();
        let folder = std::env::temp_dir().join(format!("moonlet-padding-{}-{shape:?}-{}", std::process::id(), ty.contains('^')));
        std::fs::create_dir_all(&folder).unwrap();
        let reads = p.loads().remove(0);
        for (a, b) in (0..shape[0]).flat_map(|a| (0..shape[1]).map(move |b| (a, b))).filter(|(a, b)| *a >= 3 || *b >= 5) {
            let mut x = Tensor::full(shape.to_vec(), 0.0);
            x.put(&[a, b], &Tensor::full(vec![1, 1], 9.0));
            // a file is never written over
            let folder = folder.join(format!("{a}-{b}"));
            std::fs::create_dir(&folder).unwrap();
            npy::write(&folder.join("x.npy"), &x, &Format::f64()).unwrap();
            let refuses = |device: &usize| {
                let own = block(&p.machine, &reads.ty, *device).unwrap();
                let padded = Padded::of(&p, &reads, || Ok(own.clone())).unwrap();
                let read = Inputs::Folder(&folder).read("x", (&[3, 5], padded.as_ref()), &own, &Format::f64());
                assert_eq!(read.is_err(), own[0].contains(&a) && own[1].contains(&b), "device {device}, cell {a} {b}");
                read.is_err()
            };
            assert!((0..4).filter(refuses).count() > 0, "nobody looks at the cell {a} {b}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test_case("  chip:ld1: load x ← ext → x : {a:4/chip} f64\n  return x" => "x [2..4]"; "the piece of the device")]
    #[test_case("  chip:ld1: load x ← ext → x : {a:3▹4/chip} f64\n  return x" => "x [2..3]"; "without the padding")]
    #[test_case("  chip:ld1: load x ← ext → x : {a:1▹2/chip, b:2} f64\n  return x" => "x [1..1, 0..2]"; "only padding")]
    #[test_case("  chip:lp1: loop i:2 → y : {a:4} f64 ^\n    chip:ld1: load x ← ext → p : {a:4/i} f64 ^chip\n    yield p\n  return y" => "x [0..4]"; "all if a loop reads it")]
    #[test_case("  chip:ld1: load x[a:3=2, b] ← ext → x@2 : {b:4/chip} f64\n  return x@2" => "x [2..3, 2..4]"; "the piece of an entry")]
    #[test_case("  chip:ld2: load z ← ext → z : {b:4} f64 ^\n  chip:lp1: loop i:2 carry s=z → y : {b:4} f64 ^  after(chip:ld2)\n    chip:ld1: load x[a:3=i, b] ← ext → p : {b:4} f64 ^\n    chip:e1: add s[b], p[b] → n : {b:4} f64 ^  after(chip:ld1)\n    yield n\n  return y" => "z [0..4], x [0..1, 0..4], x [1..2, 0..4]"; "an entry for every round")]
    fn what_is_needed(lines: &str) -> String {
        let p = DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n{lines}\n")).unwrap();
        Needed::of(&p, 1, &Sizes::default()).unwrap().into_iter().map(|n| format!("{} {:?}", n.input, n.block)).collect::<Vec<_>>().join(", ")
    }
}
