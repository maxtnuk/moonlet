//! A loop that goes through the pieces of a value, as one that takes them all at once:
//!
//! ```text
//! chip:lp1: loop i:4 → y : {tok:8, h:4} f32 ^             chip:lp1: loop i:1 → y : {tok:8, h:4} f32 ^
//!   chip:e1: silu x[tok/i, h] → y.i : {tok:8/i, h:4} f32    chip:e1@i: silu x[tok, h] → y@i.i : {tok:8, h:4} f32
//!   yield y.i                                               yield y@i.i
//! ```
//!
//! For the types, the rounds of a loop are what the devices of a level are. So the rules that make the pieces of all devices one value do that for
//! all rounds: the size divides by their number (L2), they begin at 0 and the results are all pieces in order or the sum of all parts (LP3),
//! and what is cut is the same value in every round (LP7).
//!
//! A loop that carries a value, or that reads another input or entry in every round, stays as it is.

use super::{with, Names, Renamed};
use moonlet::ops::Kind;
use moonlet::{Attr, Digit, FileAxis, Instr, Layer, Name, Placed, Placement};

/// `around`: the loop around the lines, whose rounds stay.
pub(super) fn at_once(lines: &mut [Placed], around: Option<&Name>, names: &mut Names) {
    for p in lines {
        let Kind::Loop { rounds, carry } = p.instr.op.kind() else { continue };
        let (name, carries) = (rounds.name.clone(), !carry.is_empty());
        let [body] = &mut p.instr.bodies[..] else { continue };
        if carries || body.lines.iter().any(|q| reads_number(&q.instr, &name)) {
            at_once(&mut body.lines, Some(&name), names);
            continue;
        }
        // two loops inside of `around` can use the same names, which have to differ when the rounds of `around` are written out
        let layer = around.unwrap_or(&name);
        let new = Renamed::of(body, layer, names);
        for q in &mut body.lines {
            new.line(&mut q.instr);
            without_digit(&mut q.instr, &name);
        }
        body.yields.iter_mut().for_each(|v| *v = new.value(v));
        at_once(&mut body.lines, around, names);
        p.instr.op = with(&p.instr.op, |a| if let Attr::Rounds(r) = a { r.count = 1 });
    }
}

/// Whether the line, or one inside of it, loads another input or entry in every round of the loop `name`.
fn reads_number(i: &Instr, name: &Name) -> bool {
    let round = |l: &Layer| matches!(l, Layer::Loop(l) if l == name);
    let load = match i.op.kind() {
        Kind::Load { source, file, .. } => source.layer.as_ref().is_some_and(round) || file.iter().any(|x| matches!(x, FileAxis::One { at, .. } if round(at))),
        _ => false,
    };
    load || i.bodies.iter().flat_map(|b| &b.lines).any(|p| reads_number(&p.instr, name))
}

/// Takes `/name` and `+name` out of the types, also of the lines inside: the one round that is left makes no pieces.
fn without_digit(i: &mut Instr, name: &Name) {
    let whole = |split: &mut Vec<Digit>| split.retain(|d| d.level != *name);
    i.op.operands_mut().iter_mut().flat_map(|x| &mut x.axes).for_each(|a| whole(&mut a.split));
    for o in std::iter::once(&mut i.out).chain(&mut i.more) {
        o.ty.axes.iter_mut().for_each(|a| whole(&mut a.split));
        match &mut o.ty.placement {
            Placement::Full(rounds) => whole(rounds),
            Placement::Marks(marks) => marks.retain(|m| m.digit.level != *name),
        }
    }
    i.bodies.iter_mut().flat_map(|b| &mut b.lines).for_each(|p| without_digit(&mut p.instr, name));
}
