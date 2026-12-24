//! What one group of devices sends to another one.

use super::{Linker, Made};
use crate::divided::{Send, TOP};
use crate::passes::lower::names::Series;
use crate::passes::lower::template::Source;
use moonlet::{Attr, BinaryName, Hop, Instr, InstrId, InstrRef, Name, Op, Operand, Placed, Value};

impl<'a> Linker<'a> {
    /// Notes for every group what it reads in place of a value that it does not have.
    pub(super) fn find_sent(&mut self) {
        let (ir, plan) = (self.ir, &self.ir.plan);
        for (k, s) in ir.bodies[TOP].sends.iter().enumerate() {
            let (name, _) = self.source(s);
            let id = InstrId { name: Series::Send.id(k + 1), layer: name.layer.clone() };
            let level = plan.crosses(s.from, s.to);
            let binary = BinaryName::new(ir.links.joint(level).link.kind.as_str()).expect("the kind of a link is a name");
            let mut to = name.clone();
            to.suffix.push(Name::new(&format!("to{}", s.to)).expect("letters and digits"));
            self.sent.insert((name, s.to), (to, InstrRef { section: None, binary, id }));
        }
    }

    /// The value that is sent.
    fn source(&self, s: &Send) -> Made {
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
            Source::Result(f, k) => self.templates[TOP].rounds[&f].outs[k].1.clone(),
            Source::Count | Source::Ones(_) => unreachable!("only the lines of a loop read these"),
            Source::Last(f) => {
                let Source::Line(l, k) = self.templates[f].passed_on() else { unreachable!("divide stops at layers that compute nothing") };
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
