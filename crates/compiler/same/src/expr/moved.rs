//! Lines that only put the axes of a value in another order. A compiler writes them if the head of a function says another order than the
//! computation gives:
//!
//! ```text
//! mul one[n1], y[n, tok] → table : {n1:1, n:4, tok:4}         y with an axis of one cell in front, if one is 1
//! lookup table[n1, n, tok], none[tok] axis=n1 → f : {tok:4, n:4}     the only entry of that axis, if none is 0: the cells of y
//! ```
//!
//! Axes have names, so `f` is the value `y`.

use super::{Exprs, Id};
use moonlet::{Instr, Name, OperandAxis, Size};
use std::collections::{BTreeSet, HashMap};

/// The products with 1 that give a value an axis of one cell, with that axis and that value.
#[derive(Default)]
pub(super) struct Longer(HashMap<Id, (Name, Id)>);

fn names(axes: &[OperandAxis]) -> BTreeSet<&Name> {
    axes.iter().map(|a| &a.name).collect()
}

impl Longer {
    /// Notes what `i` makes, the expression `made` of `reads`, if it is such a product.
    pub(super) fn note(&mut self, exprs: &Exprs, i: &Instr, reads: &[Id], made: Id) {
        let ("mul", [a, b], [x, y]) = (i.op.mnemonic(), i.op.operands(), reads) else { return };
        for (one, id, of, value) in [(a, x, b, y), (b, y, a, x)] {
            let [axis] = &one.axes[..] else { continue };
            let single = i.out.ty.axes.iter().any(|a| a.name == axis.name && a.size == Size::Exact(1));
            if single && exprs.number(*id) == Some(1) && !names(&of.axes).contains(&axis.name) {
                self.0.insert(made, (axis.name.clone(), *value));
            }
        }
    }

    /// The value whose cells `i` gives in another order, if it does only that.
    pub(super) fn moved(&self, exprs: &Exprs, i: &Instr, reads: &[Id]) -> Option<Id> {
        let ("lookup", [table, _], [from, ids]) = (i.op.mnemonic(), i.op.operands(), reads) else { return None };
        let (axis, of) = self.0.get(from)?;
        let mut left = names(&table.axes);
        // with an axis that only the numbers have, the cells would be there several times
        let all = left.remove(axis) && left == i.out.ty.axes.iter().map(|a| &a.name).collect();
        (all && exprs.number(*ids) == Some(0)).then_some(*of)
    }
}

#[cfg(test)]
mod tests {
    use crate::Whole;
    use moonlet::ops::Instructions;
    use moonlet::System;
    use test_case::test_case;

    const LINES: &str = "  chip:ld1: load y ← ext → y : {n:4, tok:4} f32 ^
  chip:e1: position axis=n1 → p : {n1:1} i32 ^
  chip:e2: offset p[n1] by=1 → i : {n1:1} i32 ^  after(chip:e1)
  chip:e3: convert i[n1] → one : {n1:1} f32 ^  after(chip:e2)
  chip:e4: mul one[n1], y[n, tok] → table : {n1:1, n:4, tok:4} f32 ^  after(chip:e3, chip:ld1)
  chip:e5: position axis=tok → q : {tok:4} i32 ^
  chip:e6: scale q[tok] by=0 → none : {tok:4} i32 ^  after(chip:e5)
  chip:e7: lookup table[n1, n, tok], none[tok] axis=n1 → f : {tok:4, n:4} f32 ^  after(chip:e4, chip:e6)
";

    /// Whether `f` is `y`, with these parts of the lines written in another way.
    #[test_case(&[] => true; "as they are")]
    #[test_case(&[("mul one[n1], y[n, tok]", "mul y[n, tok], one[n1]")] => true; "the ones second")]
    #[test_case(&[("[tok] by=0", "[tok] by=1")] => false; "other entries")]
    #[test_case(&[("[n1] by=1", "[n1] by=2")] => false; "twice the value")]
    #[test_case(&[("n1:1", "n1:2"), ("chip:e2: offset p[n1]", "chip:e0: scale p[n1] by=0 → p0 : {n1:2} i32 ^  after(chip:e1)\n  chip:e2: offset p0[n1]"), ("^  after(chip:e1)\n  chip:e3", "^  after(chip:e0)\n  chip:e3")] => false; "two cells that are 1")]
    #[test_case(&[("y : {n:4", "y : {n1:1, n:4"), ("y[n,", "y[n1, n,")] => false; "a value that has the axis already")]
    #[test_case(&[("mul one", "add one")] => false; "one more")]
    #[test_case(&[("axis=tok", "axis=k"), ("q : {tok:4}", "q : {k:4}"), ("q[tok]", "q[k]"), ("none : {tok:4}", "none : {k:4}"), ("none[tok]", "none[k]"), ("f : {tok:4, n:4}", "f : {k:4, n:4, tok:4}")] => false; "an axis more")]
    fn moved(other: &[(&str, &str)]) -> bool {
        let lines = other.iter().fold(LINES.to_string(), |t, (a, b)| {
            assert!(t.contains(a), "{a}");
            t.replace(a, b)
        });
        let system = System::parse("s", &format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n{lines}  return f\n")).unwrap();
        let whole = Whole::of(&system, &Instructions::standard()).unwrap();
        let id = |name: &str| system.program.instrs.iter().map(|p| &p.instr.out.name).find(|v| v.to_string() == name).and_then(|v| whole.value(v)).unwrap();
        id("f") == id("y")
    }
}
