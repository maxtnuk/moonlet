//! Axes with an upper bound, `tok:..4096`: their sizes, which are known when a program starts (SPEC 1.6).
//!
//! What a program with bounds means is said by programs without: for every size up to the bound, it is the one with that number in the
//! place of the bound ([`Sizes::ty`], [`Sizes::instr`]). `tok:..4096▹×8{0}` becomes `tok:5▹8{0}` for 5 cells, and for 8 cells `tok:8▹8{0}`,
//! which adds nothing. A backend sees only these programs, so it has to know nothing of bounds.

use crate::ops::{Attr, Kind};
use crate::types::{Axis, Instr, Name, Size, Type, Value};
use std::collections::BTreeMap;

/// The size of every axis that has a bound.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sizes(BTreeMap<Name, usize>);

/// Why a program cannot start with these inputs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SizesError {
    #[error("the axis {axis} has {size} entries in {from}, but the program was compiled for at most {max}. Compile it again with a larger bound: dim {axis}:..{size}")]
    TooLarge { axis: Name, size: usize, max: usize, from: String },
    #[error("the axis {axis} has no entries in {from}. It needs at least 1")]
    Empty { axis: Name, from: String },
    #[error("the axis {axis} has {} entries in {} and {} in {}. In one run it has one size", .first.0, .first.1, .second.0, .second.1)]
    Differs { axis: Name, first: (usize, String), second: (usize, String) },
    #[error("nothing says how many entries the axis {axis} has: no input has it")]
    Missing { axis: Name },
}

/// An input of a program, and the shape that its file has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Given<'a> {
    pub name: String,
    pub ty: &'a Type,
    pub shape: Vec<usize>,
}

/// An axis with an upper bound that `rename` gives another name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Renamed {
    pub from: Name,
    pub to: Name,
    /// The bound of the new axis.
    pub max: usize,
}

impl Renamed {
    /// Those of some lines, each once.
    pub fn all(instrs: &[&Instr]) -> Vec<Renamed> {
        let mut all: Vec<Renamed> = vec![];
        for i in instrs {
            let [Attr::Renaming { from, to, .. }] = i.op.attrs() else { continue };
            let Some(max) = i.out.ty.axes.iter().find(|a| a.name == *to).and_then(|a| a.size.bound()) else { continue };
            let one = Renamed { from: from.clone(), to: to.clone(), max };
            if !all.contains(&one) {
                all.push(one);
            }
        }
        all
    }
}

impl Sizes {
    /// The sizes that the inputs have. An axis that `rename` makes has the size of the one that it was. All axes of `instrs` are
    /// looked at, so the result does for each of them.
    pub fn find(given: &[Given], instrs: &[&Instr]) -> Result<Sizes, SizesError> {
        let found = Sizes::of_inputs(given, &Renamed::all(instrs))?;
        let mut axes = instrs.iter().flat_map(|i| i.outs()).flat_map(|o| &o.ty.axes);
        match axes.find(|a| a.size.bound().is_some() && !found.0.contains_key(&a.name)) {
            Some(a) => Err(SizesError::Missing { axis: a.name.clone() }),
            None => Ok(found),
        }
    }

    /// Like [`Sizes::find`], for a program of which only the renamed axes are known. An axis that has no size is not noticed.
    pub fn of_inputs(given: &[Given], renamed: &[Renamed]) -> Result<Sizes, SizesError> {
        let mut found: BTreeMap<Name, (usize, String)> = BTreeMap::new();
        for g in given {
            // a file with another number of axes is refused when it is read
            for (a, &n) in g.ty.axes.iter().zip(&g.shape).filter(|_| g.ty.axes.len() == g.shape.len()) {
                if let Some(max) = a.size.bound() {
                    note(&mut found, &a.name, (n, g.name.clone()), max)?;
                }
            }
        }
        // the lines of several devices do not have to be in one order
        loop {
            let before = found.len();
            for r in renamed {
                if let Some((n, by)) = found.get(&r.from).cloned() {
                    note(&mut found, &r.to, (n, by), r.max)?;
                }
            }
            if found.len() == before {
                break;
            }
        }
        Ok(Sizes(found.into_iter().map(|(a, (n, _))| (a, n)).collect()))
    }

    /// The size of one axis.
    pub fn get(&self, axis: &str) -> Option<usize> {
        self.0.iter().find(|(a, _)| a.as_str() == axis).map(|(_, n)| *n)
    }

    /// Whether no axis has a bound.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = (&Name, usize)> {
        self.0.iter().map(|(a, n)| (a, *n))
    }

    /// The type with these sizes. The same formula as for a size that is known when the program is compiled.
    pub fn ty(&self, ty: &Type) -> Result<Type, SizesError> {
        let axis = |a: &Axis| {
            let of = |max: usize| {
                let n = *self.0.get(&a.name).ok_or_else(|| SizesError::Missing { axis: a.name.clone() })?;
                if n > max { Err(SizesError::TooLarge { axis: a.name.clone(), size: n, max, from: "an input".to_string() }) } else { Ok(n) }
            };
            let size = match a.size {
                Size::UpTo(max) => Size::Exact(of(max)?),
                Size::PaddedUpTo { max, parts, value } => of(max).map(|n| Size::Padded { actual: n, to: n.next_multiple_of(parts), value })?,
                known => known,
            };
            Ok(Axis { size, ..a.clone() })
        };
        Ok(Type { axes: ty.axes.iter().map(axis).collect::<Result<_, _>>()?, ..ty.clone() })
    }

    /// The line with these sizes, and the lines inside of it.
    pub fn instr(&self, i: &Instr) -> Result<Instr, SizesError> {
        let value = |v: &Value| Ok(Value { name: v.name.clone(), ty: self.ty(&v.ty)? });
        let mut made = Instr { out: value(&i.out)?, more: i.more.iter().map(value).collect::<Result<_, _>>()?, ..i.clone() };
        let axis = match i.op.kind() {
            Kind::Compute(_) => i.op.axis("axis").ok().cloned(),
            _ => None,
        };
        let padded = made.out.ty.axes.iter().find(|a| Some(&a.name) == axis.as_ref()).map(|a| a.size);
        for a in made.op.attrs_mut() {
            if let (Attr::ResizeUpTo { .. }, Some(Size::Padded { actual, to, .. })) = (&*a, padded) {
                *a = Attr::Resize { from: actual, to };
            }
        }
        for p in made.bodies.iter_mut().flat_map(|b| &mut b.lines) {
            p.instr = self.instr(&p.instr)?;
        }
        Ok(made)
    }
}

/// `tok=5, t=5`
impl std::fmt::Display for Sizes {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.iter().enumerate().try_for_each(|(k, (a, n))| write!(f, "{}{a}={n}", if k > 0 { ", " } else { "" }))
    }
}

fn note(found: &mut BTreeMap<Name, (usize, String)>, axis: &Name, (n, from): (usize, String), max: usize) -> Result<(), SizesError> {
    let axis = axis.clone();
    match found.get(&axis) {
        _ if n == 0 => Err(SizesError::Empty { axis, from }),
        _ if n > max => Err(SizesError::TooLarge { axis, size: n, max, from }),
        Some(first) if first.0 != n => Err(SizesError::Differs { axis, first: first.clone(), second: (n, from) }),
        Some(_) => Ok(()),
        None => {
            found.insert(axis, (n, from));
            Ok(())
        }
    }
}
