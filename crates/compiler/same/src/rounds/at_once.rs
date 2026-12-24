//! A loop that goes through the pieces of a value, as one that takes them all at once:
//!
//! ```text
//! chip:lp1: loop i:4 → y : {tok:8, h:4} f32 ^             chip:lp1: loop i:1 → y : {tok:8, h:4} f32 ^
//!   chip:e1: silu x[tok/i, h] → y.i : {tok:8/i, h:4} f32    chip:e1@i: silu x[tok, h] → y@i.i : {tok:8, h:4} f32
//!   yield y.i                                               yield y@i.i
//! ```
//!
//! For the types, the rounds of a loop are what the devices of a level are: `/i` says which piece a round has and `+i` which part of a sum.
//! So the rules that make the pieces of all devices one value make those of all rounds one too: the size divides by the number of rounds (L2),
//! the rounds begin at 0 and the results are all pieces in their order or the sum of all parts (LP3), and what is cut is the same value in every round (LP7).
//!
//! That holds only if the rounds do not differ in anything else. A loop that carries a value, or that reads another input or entry in every
//! round, stays as it is.

use super::Names;
use moonlet::ops::Kind;
use moonlet::{Attr, Digit, FileAxis, Instr, InstrId, Layer, Name, Op, Placed, Placement, Value, ValueName};
use std::collections::HashMap;

/// Changes the loops in these lines. `around`: the loop around them whose rounds stay, if there is one.
pub(super) fn at_once(lines: &mut [Placed], around: Option<&Name>, names: &mut Names) {
    for p in lines {
        let Kind::Loop { rounds, carry } = p.instr.op.kind() else { continue };
        let (name, carries) = (rounds.name.clone(), !carry.is_empty());
        let [body] = &mut p.instr.bodies[..] else { continue };
        if carries || body.lines.iter().any(|q| reads_number(&q.instr, &name)) {
            at_once(&mut body.lines, Some(&name), names);
            continue;
        }
        // names in two loops can be the same, and in every round of the one around them they have to differ
        let layer = around.unwrap_or(&name);
        let values = body.lines.iter().flat_map(|q| q.instr.outs()).map(|o| (o.name.clone(), names.value(&o.name, layer))).collect();
        let ids = body.lines.iter().map(|q| (q.instr.id.clone(), names.id(&q.instr.id, layer))).collect();
        let new = New { name: &name, values, ids };
        body.lines.iter_mut().for_each(|q| new.line(&mut q.instr));
        body.yields.iter_mut().for_each(|v| new.value(v));
        at_once(&mut body.lines, around, names);
        p.instr.op = with(&p.instr.op, |a| if let Attr::Rounds(r) = a { r.count = 1 });
    }
}

/// The same line with other attributes.
fn with(op: &Op, change: impl Fn(&mut Attr)) -> Op {
    let mut attrs = op.attrs().to_vec();
    attrs.iter_mut().for_each(change);
    Op::of(op.def().clone(), op.operands().to_vec(), attrs).expect("attributes of the same kinds fit")
}

/// Whether an input or an entry that the line reads, or one inside of it, is that of the round.
fn reads_number(i: &Instr, name: &Name) -> bool {
    let round = |l: &Layer| matches!(l, Layer::Loop(l) if l == name);
    let load = match i.op.kind() {
        Kind::Load { source, file, .. } => source.layer.as_ref().is_some_and(round) || file.iter().any(|x| matches!(x, FileAxis::One { at, .. } if round(at))),
        _ => false,
    };
    load || i.bodies.iter().flat_map(|b| &b.lines).any(|p| reads_number(&p.instr, name))
}

/// What becomes of the lines of a body.
struct New<'a> {
    /// The loop whose pieces are no longer there.
    name: &'a Name,
    values: HashMap<ValueName, ValueName>,
    ids: HashMap<InstrId, InstrId>,
}

impl New<'_> {
    fn value(&self, v: &mut ValueName) {
        if let Some(new) = self.values.get(v) {
            *v = new.clone();
        }
    }

    fn whole(&self, split: &mut Vec<Digit>) {
        split.retain(|d| d.level != *self.name);
    }

    fn made(&self, o: &mut Value) {
        self.value(&mut o.name);
        o.ty.axes.iter_mut().for_each(|a| self.whole(&mut a.split));
        if let Placement::Marks(marks) = &mut o.ty.placement {
            marks.retain(|m| m.digit.level != *self.name);
        }
    }

    fn line(&self, i: &mut Instr) {
        if let Some(id) = self.ids.get(&i.id) {
            i.id = id.clone();
        }
        // the name of an input is not that of a value
        let load = matches!(i.op.kind(), Kind::Load { .. });
        for x in i.op.operands_mut() {
            if !load {
                self.value(&mut x.value);
            }
            x.axes.iter_mut().for_each(|a| self.whole(&mut a.split));
        }
        if matches!(i.op.kind(), Kind::Loop { .. }) {
            i.op = with(&i.op, |a| if let Attr::Carry(all) = a { all.iter_mut().for_each(|c| self.value(&mut c.first)) });
        }
        std::iter::once(&mut i.out).chain(&mut i.more).for_each(|o| self.made(o));
        i.after.iter_mut().for_each(|r| r.id = self.ids.get(&r.id).unwrap_or(&r.id).clone());
        for b in &mut i.bodies {
            b.lines.iter_mut().for_each(|p| self.line(&mut p.instr));
            b.yields.iter_mut().for_each(|v| self.value(v));
        }
    }
}
