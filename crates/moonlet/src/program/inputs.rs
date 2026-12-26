//! What a `load` reads: all of an input, or one entry of some of its axes (SPEC 1.1).

use crate::ops::Kind;
use crate::types::{Axis, FileAxis, Instr, Layer, Name, Size, Type, ValueName};
use std::ops::Range;

/// For `load w[layer:4=0, h] ← ext → w@0 : {h:8/chip} f32` it is `{layer:4, h:8/chip} f32`, and the entry is 0 of `layer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loaded<'a> {
    pub source: &'a ValueName,
    /// The type of the whole input. Its axes are split as those of the result are.
    pub ty: Type,
    /// Which of its axes the result does not have, by their numbers, and the entry that is read. Empty if the input is read whole.
    pub entry: Vec<(usize, Layer)>,
}

impl Instr {
    /// `None` if this is no `load`.
    pub fn loaded(&self) -> Option<Loaded<'_>> {
        self.loaded_as(&self.out.ty)
    }

    /// As if its result had this type, such as the one with padding that a `pad` makes of it.
    pub fn loaded_as(&self, result: &Type) -> Option<Loaded<'_>> {
        let Kind::Load { source, file, .. } = self.op.kind() else { return None };
        let mut ty = result.clone();
        let mut entry = vec![];
        if !file.is_empty() {
            let own = std::mem::take(&mut ty.axes);
            for a in file {
                match a {
                    FileAxis::All(name) => ty.axes.extend(own.iter().find(|o| o.name == *name).cloned()),
                    FileAxis::One { name, size, at } => {
                        entry.push((ty.axes.len(), at.clone()));
                        ty.axes.push(Axis { name: name.clone(), size: Size::Exact(*size), split: vec![] });
                    }
                }
            }
        }
        Some(Loaded { source, ty, entry })
    }
}

impl Loaded<'_> {
    /// The same in one round of the loops around the line: `number` gives the number of the round for the name of a loop.
    pub fn in_rounds(self, number: impl Fn(&Name) -> Option<usize>) -> Self {
        Loaded { entry: self.entry.into_iter().map(|(k, at)| (k, at.in_rounds(&number))).collect(), ..self }
    }

    /// The entry in numbers. `None` if one of them is still the name of a loop, as in `w[layer:4=l, h]`.
    pub fn numbers(&self) -> Option<Vec<(usize, usize)>> {
        self.entry.iter().map(|(k, at)| if let Layer::Number(n) = at { Some((*k, *n)) } else { None }).collect()
    }
}

/// The cells that a device reads: `own` along the axes that the result has, and one entry along the others. `own` has all axes of the input;
/// what it says about those of `entry` does not count.
pub fn at_entry(mut own: Vec<Range<usize>>, entry: &[(usize, usize)]) -> Vec<Range<usize>> {
    entry.iter().for_each(|(k, n)| own[*k] = *n..n + 1);
    own
}

/// The shape of what is read, from the `shape` of the whole input.
pub fn without_entry(shape: &[usize], entry: &[(usize, usize)]) -> Vec<usize> {
    shape.iter().enumerate().filter(|(k, _)| entry.iter().all(|e| e.0 != *k)).map(|(_, n)| *n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("load w ← ext → w : {h:4} f32 ^" => "w {h:4} f32 ^ []"; "all of it")]
    #[test_case("load w[layer:4=1, h] ← ext → w@1 : {h:4/chip} f32" => "w {layer:4, h:4/chip} f32 [(0, 1)]"; "the first axis")]
    #[test_case("load w[h, layer:4=1] ← ext → w@1 : {h:4} f32 ^" => "w {h:4, layer:4} f32 ^ [(1, 1)]"; "the last axis")]
    #[test_case("load w@3[a:2=1, h, b:5=0] ← ext → x : {h:4} f32 ^" => "w@3 {a:2, h:4, b:5} f32 ^ [(0, 1), (2, 0)]"; "two axes")]
    #[test_case("load w[layer:4=l] ← ext → w@l : {} f32 ^" => "w {layer:4} f32 ^ [(0, 2)]"; "that of a round")]
    fn what_is_read(line: &str) -> String {
        let i: Instr = format!("ld1: {line}").parse().unwrap();
        assert_eq!(i.to_string(), format!("ld1: {line}"));
        let l = i.loaded().unwrap().in_rounds(|_| Some(2));
        format!("{} {} {:?}", l.source, l.ty, l.numbers().unwrap())
    }

    #[test]
    fn cells_of_an_entry() {
        assert_eq!(at_entry(vec![0..4, 2..4, 0..9], &[(0, 3), (2, 5)]), [3..4, 2..4, 5..6]);
        assert_eq!(without_entry(&[1, 2, 1, 7], &[(0, 3), (2, 5)]), [2, 7]);
        assert!(line("load w[layer:4=l] ← ext → w@l : {} f32 ^").loaded().unwrap().numbers().is_none());
    }

    fn line(text: &str) -> Instr {
        format!("ld1: {text}").parse().unwrap()
    }
}
