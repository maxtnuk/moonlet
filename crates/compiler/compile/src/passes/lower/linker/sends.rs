//! What one group of devices sends to another one.

use super::{Linker, Made};
use crate::passes::divided::Send;
use crate::passes::lower::template::Source;
use crate::passes::lower::TOP;
use moonlet::{Attr, Hop, Instr, Op, Operand, Placed, Value};

impl<'a> Linker<'a> {
    /// The value that is sent.
    pub(super) fn source(&self, s: &Send) -> Made {
        let made = self.templates[TOP].from[&s.value];
        match (made, s.layer) {
            (Source::Last(f), Some(l)) => self.passed(f, l + 1),
            _ => self.outer(made),
        }
    }

    pub(super) fn send(&self, s: &Send) -> Placed {
        let plan = &self.ir.plan;
        let (x, at) = self.source(s);
        let mut ty = match self.templates[TOP].from[&s.value] {
            Source::Input(v) => plan.shape_type(&self.ir.bodies[TOP].values[v].shape),
            Source::Line(l, k) => self.templates[TOP].lines[l].makes[k].1.clone(),
            Source::Last(f) => {
                let Source::Line(l, k) = self.templates[f].returned else { unreachable!("divide stops at layers that compute nothing") };
                self.templates[f].lines[l].makes[k].1.clone()
            }
        };
        ty.owner = plan.owner(Some(s.to));
        let hops = plan.hops(s.from, s.to).into_iter().map(|(d, from, to)| Hop { digit: plan.names(&[d]).remove(0), from, to }).collect();
        let op = Op::new("send", vec![Operand { value: x.clone(), axes: vec![] }], vec![Attr::Hops(hops)]).expect("send is always there");
        let (name, this) = self.sent[&(x, s.to)].clone();
        Placed { binary: this.binary, instr: Instr { id: this.id, op, out: Value { name, ty }, more: vec![], after: vec![at], bodies: vec![] } }
    }
}
