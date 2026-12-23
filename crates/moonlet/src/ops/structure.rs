//! `load`, `send`, `move` and `loop`, of which [`Kind`] says why they are not like the others. And `position`, the only instruction that
//! computes something from nothing.

use super::{Attr, AttrKind, Def, ForTools, Instruction, Kind, Muls, Op, Syntax};
use crate::dtype;
use crate::types::{Type, ValueName};
use crate::rule::Rule;
use crate::verify::{Expected, State, Transfer};

struct Load(Syntax);
struct Send(Syntax);
struct Move(Syntax);
struct Loop(Syntax);
struct Position(Syntax);

pub(super) fn all() -> Vec<Def> {
    let tail = |s| Syntax { tail: " ← ext", ..s };
    vec![
        Load(tail(Syntax::names("load", 1)).attr("at", AttrKind::Coords)).into(),
        Send(Syntax::names("send", 1).attr("", AttrKind::Hops)).into(),
        Move(Syntax::names("move", 1).attr("from", AttrKind::Program)).into(),
        Loop(Syntax::names("loop", 0).attr("", AttrKind::Rounds).attr("carry", AttrKind::Carry)).into(),
        Position(Syntax::names("position", 0).attr("axis", AttrKind::Axis)).into(),
    ]
}

/// The one operand. An [`Op`] always fits its syntax.
fn x(op: &Op) -> &ValueName {
    &op.operands[0].value
}

impl Instruction for Load {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, op: &'a Op) -> Kind<'a> {
        let Attr::Coords(at) = &op.attrs[0] else { unreachable!("load has at=") };
        Kind::Load { source: x(op), at }
    }

    fn transfer(&self, op: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        match self.kind(op) {
            Kind::Load { at: [], .. } => Some(Expected::Load),
            _ => Some(Expected::Outside("the at= of load")),
        }
    }

    fn output_rule(&self) -> Rule {
        Rule::LD2
    }
}

impl Instruction for Send {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, op: &'a Op) -> Kind<'a> {
        let Attr::Hops(hops) = &op.attrs[0] else { unreachable!("send has from= and to=") };
        Kind::Send { x: x(op), hops }
    }

    fn transfer(&self, op: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let Kind::Send { hops, .. } = self.kind(op) else { return None };
        let mut s = State::of(made[0]);
        if hops.iter().all(|h| h.from == h.to) {
            t.bad(Rule::SD3, "from and to must differ".to_string());
        }
        let before = s.to_string();
        for h in hops {
            match s.owner.iter_mut().find(|c| c.digit == h.digit && c.index == h.from) {
                Some(c) => c.index = h.to,
                None => {
                    t.bad(Rule::SD1, format!("the owner of the value sent must be @{}:{}, found {before}", h.digit, h.from));
                    return None;
                }
            }
        }
        Some(Expected::Exact(s))
    }

    fn output_rule(&self) -> Rule {
        Rule::SD2
    }
}

impl Instruction for Move {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, op: &'a Op) -> Kind<'a> {
        let Attr::Program(from) = &op.attrs[0] else { unreachable!("move has from=") };
        Kind::Move { x: x(op), from }
    }

    fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        // the input is in another program; the verifier compares the two (SPEC 3.7)
        Some(Expected::Outside("move, whose input is in another program"))
    }

    fn output_rule(&self) -> Rule {
        Rule::MV2
    }
}

impl Instruction for Loop {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, op: &'a Op) -> Kind<'a> {
        let [Attr::Rounds(rounds), Attr::Carry(carry)] = &op.attrs[..] else { unreachable!("loop has rounds and carry") };
        Kind::Loop { rounds, carry }
    }

    /// Nothing follows from the operands alone; the verifier compares what goes in, around and out.
    fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        None
    }

    fn output_rule(&self) -> Rule {
        Rule::LP4
    }
}

/// The number of each cell along an axis, counted in the whole value and not in the piece of a device. That is why it needs an instruction:
/// every other one computes the same whatever piece it is given.
impl Instruction for Position {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Compute
    }

    fn transfer(&self, op: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        Some(Expected::Stated { axes: vec![op.axis("axis").ok()?.clone()], elem: dtype::i32() })
    }

    fn output_rule(&self) -> Rule {
        Rule::PO1
    }

    fn for_tools(&self) -> ForTools {
        ForTools { muls: Muls::None, exact: true, ..ForTools::default() }
    }
}
