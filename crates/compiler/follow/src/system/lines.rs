//! The lines of the system that a function of the run can stand for: what goes in and comes out, and which of the axes can be divided.
//!
//! ```text
//! op rule q{*, tok, kd}, g{*, tok} → {*, tok}                      kd and tok are whole, all others are kept
//! rule q[t, head/chip, kd], g[t, head/chip] tok=t kd=kd → y        t is tok, and head is one of the others
//! ```

use moonlet::ops::{AttrKind, AxisRule};
use moonlet::{Attr, Instr};
use moonlet_same::Id;
use crate::system::Program;
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LineAxis {
    pub(crate) name: String,
    /// The attribute that names it. `None` for one of `*`.
    pub(crate) key: Option<&'static str>,
    pub(crate) rule: AxisRule,
}

#[derive(Debug, Clone)]
pub(crate) struct Line {
    pub(crate) op: String,
    /// The names of the operands in the definition.
    pub(crate) operands: Vec<String>,
    pub(crate) reads: Vec<Id>,
    /// The operands that can be the parts of a sum, if all of one group are. Then the result is one too.
    pub(crate) linear: Vec<Vec<usize>>,
    pub(crate) axes: Vec<LineAxis>,
    /// `eps=1e-6`: the attributes that are no axes.
    pub(crate) numbers: Vec<(&'static str, f64)>,
    pub(crate) results: Vec<Id>,
    /// For each device how often it has this line.
    pub(crate) on: Vec<usize>,
}

impl Line {
    pub(crate) fn axis(&self, name: &str) -> Option<&LineAxis> {
        self.axes.iter().find(|a| a.name == name)
    }

    /// `None` if the definition is no text, or has an attribute that is neither an axis nor a number, such as `rename`.
    fn of(i: &Instr, program: &Program) -> Option<Line> {
        let def = i.op.def().definition()?;
        if !def.attributes().all(|(_, k)| matches!(k, AttrKind::Axis | AttrKind::Axes | AttrKind::NewAxis | AttrKind::Number | AttrKind::Decimal)) {
            return None;
        }
        let results: Vec<Id> = i.outs().map(|o| program.whole.value(&o.name)).collect::<Option<_>>()?;
        // such as the last part of an instruction that is done in parts
        if results.iter().any(|id| program.whole.all()[*id].op != i.op.mnemonic()) {
            return None;
        }
        let keys: Vec<(&'static str, String)> = i.op.named_attrs().flat_map(|(key, a)| match a {
            Attr::Axis(n) | Attr::NewAxis { name: n, .. } => vec![(key, n.to_string())],
            Attr::Axes(all) => all.iter().map(|n| (key, n.to_string())).collect(),
            _ => vec![],
        }).collect();
        let numbers = i.op.named_attrs().filter_map(|(key, a)| match a {
            Attr::Number(n) => Some((key, *n as f64)),
            Attr::Decimal(n) => Some((key, n.get())),
            _ => None,
        }).collect();
        let mut axes: Vec<LineAxis> = vec![];
        for a in i.op.operands().iter().flat_map(|o| o.axes.iter().map(|a| &a.name)).chain(i.outs().flat_map(|o| o.ty.axes.iter().map(|a| &a.name))) {
            if axes.iter().all(|b| a.as_str() != b.name) {
                let key = keys.iter().find(|(_, n)| a.as_str() == n).map(|k| k.0);
                axes.push(LineAxis { name: a.to_string(), key, rule: def.axis_rule(&i.op, a) });
            }
        }
        Some(Line {
            op: i.op.mnemonic().into(),
            operands: def.operands().map(|o| o.to_string()).collect(),
            reads: i.op.operands().iter().map(|o| program.whole.value(&o.value)).collect::<Option<_>>()?,
            linear: def.linear().collect(),
            axes,
            numbers,
            results,
            on: (0..program.devices).map(|k| usize::from(program.holds(&i.out.ty, k))).collect(),
        })
    }
}

impl Program {
    /// Notes a line that computes, if a function can stand for it. Two lines that compute one value are noted once.
    pub(super) fn add_line(&mut self, i: &Instr) {
        let Some(line) = Line::of(i, self) else { return };
        match self.line_of.get(&line.results) {
            Some(k) => self.lines[*k].on.iter_mut().zip(line.on).for_each(|(a, b)| *a += b),
            None => {
                self.line_of.insert(line.results.clone(), self.lines.len());
                self.lines.push(line);
            }
        }
    }

    /// Whether one of them is made of the other in steps that add up no axis: `silu(x + b)` of `x`. If the system gathers one of the two, no step between them needs the gathered
    /// axis whole, and so a run can put the pieces together before or after these steps.
    pub(crate) fn one_of_the_other(&self, a: Id, b: Id) -> bool {
        self.made_of(a, b) || self.made_of(b, a)
    }

    fn made_of(&self, made: Id, of: Id) -> bool {
        let (mut next, mut seen) = (vec![made], HashSet::from([made]));
        while let Some(id) = next.pop() {
            for read in self.steps().filter(|l| l.results.contains(&id)).flat_map(|l| l.reads.iter().copied()) {
                if read == of {
                    return true;
                }
                if seen.insert(read) {
                    next.push(read);
                }
            }
        }
        false
    }

    /// Without a `matmul`: a rank that does it on the other side of a gather computes what the system divides.
    fn steps(&self) -> impl Iterator<Item = &Line> {
        self.lines.iter().filter(|l| l.axes.iter().all(|a| a.rule != AxisRule::Sum))
    }

    /// Such a step that computes this.
    pub(crate) fn step_of(&self, made: Id) -> Option<&Line> {
        self.steps().find(|l| l.results.contains(&made))
    }

    /// Whether such a step computes `made` from the input `of`, on the way to `end`.
    pub(crate) fn is_step_to(&self, made: Id, of: Id, end: Id) -> bool {
        self.steps().any(|l| l.results.contains(&made) && l.reads.contains(&of)) && (made == end || self.made_of(end, made))
    }

    pub(crate) fn has(&self, op: &str) -> bool {
        self.whole.all().iter().any(|e| e.op == op)
    }

    /// How many values each device computes with this instruction.
    pub(crate) fn lines_of(&self, op: &str, device: usize) -> usize {
        self.lines.iter().filter(|l| l.op == op && l.on[device] > 0).count()
    }
}
