//! What a loop makes of the rounds that it counts: the entry that a round reads, and the values of all rounds as one tensor.

use super::Comparison;
use crate::expr::{Expr, Id};
use crate::Unclear;
use moonlet::error::UnrollError;
use moonlet::ops::Attr;
use moonlet::{Instr, Placed};

impl Comparison<'_> {
    /// The entry that a `select` reads of the values of all rounds, or a `lookup` with a known number of any value, as the model has it. `None` for any
    /// other line, and for a `lookup` that is in the model.
    pub(super) fn entry(&mut self, i: &Instr) -> Option<Id> {
        let read = |v| self.lines.values.get(v).copied();
        if let ("select", [table], [Attr::Axis(axis), Attr::Number(k)]) = (i.op.mnemonic(), i.op.operands(), i.op.attrs()) {
            return self.round(read(&table.value)?, axis.as_str(), usize::try_from(*k).ok()?);
        }
        let ([table, ids], [Attr::Axis(axis)]) = (i.op.operands(), i.op.attrs()) else { return None };
        if i.op.mnemonic() != "lookup" || !ids.axes.is_empty() {
            return None;
        }
        let axis = axis.to_string();
        let (table, ids) = (read(&table.value)?, read(&ids.value)?);
        let index = usize::try_from(self.exprs.number(ids)?).ok()?;
        let elem = i.out.ty.elem.to_string();
        let as_written = Expr { op: "lookup".into(), attrs: vec![axis.clone()], reads: vec![table, ids], result: 0, elem: elem.clone() };
        if self.exprs.find(as_written).is_some() {
            return None;
        }
        Some(self.round(table, &axis, index).unwrap_or_else(|| self.exprs.add(Expr::select(table, &axis, index, elem))))
    }

    /// What round `k` gave, if `all` are the values of all rounds along `axis`.
    fn round(&self, all: Id, axis: &str, k: usize) -> Option<Id> {
        let e = self.exprs.get(all);
        let here = (e.op == STACK).then(|| (&e.attrs[0], &e.reads));
        let (along, all) = here.or_else(|| self.model.stacks.iter().find(|(_, id)| **id == all).map(|((axis, all), _)| (axis, all)))?;
        all.get(k).copied().filter(|id| along == axis && self.exprs.get(*id).elem == e.elem)
    }

    /// Whether `p` puts together the values of all rounds, and only single ones of them are read. The model can read these without it.
    pub(super) fn only_entries(&self, p: &Placed) -> bool {
        let (name, id) = (&p.instr.out.name, self.lines.values[&p.instr.out.name]);
        let one = |r: &Placed| self.exprs.get(id).reads.contains(&self.lines.values[&r.instr.out.name]);
        let program = &self.system.program.instrs;
        self.exprs.get(id).op == STACK && !self.system.returns.contains(name) && program.iter().filter(|r| r.instr.reads().contains(&name)).all(one)
    }

    /// The values of all rounds, if `p` puts them together. An error if the rounds multiply them by something else than 1.
    pub(super) fn stacked(&mut self, p: &Placed) -> Result<Option<Id>, Unclear> {
        let Some(one) = self.ones.get(&p.instr.out.name) else { return Ok(None) };
        if self.exprs.number(self.lines.read(p.at(), one)?) != Some(1) {
            return Err(UnrollError::Pieces { line: Box::new(p.at()) }.into());
        }
        let [Attr::Join { to, .. }] = p.instr.op.attrs() else { unreachable!("`rounds` writes a join") };
        let all = p.instr.op.operands().iter().map(|x| self.lines.read(p.at(), &x.value)).collect::<Result<Vec<_>, _>>()?;
        let elem = p.instr.out.ty.elem.to_string();
        // to multiply a value by a 1 of another element type can round it
        let exact = all.iter().all(|id| self.exprs.get(*id).elem == elem);
        let stack = (to.to_string(), all);
        Ok(Some(match self.model.stacks.get(&stack) {
            Some(id) if exact => *id,
            _ => self.exprs.add(Expr { op: STACK.into(), attrs: vec![stack.0], reads: stack.1, result: 0, elem }),
        }))
    }

    /// Why the values `id` of all rounds are not the value `want` of the model. `None` if `id` is something else.
    pub(super) fn other_rounds(&self, id: Id, want: Id) -> Option<String> {
        let a = self.exprs.get(id);
        if a.op != STACK {
            return None;
        }
        let Some(((axis, all), _)) = self.model.stacks.iter().find(|(_, x)| **x == want) else {
            return Some(format!("it is one value for each {} here, and not in the model", a.attrs[0]));
        };
        Some(if *axis != a.attrs[0] {
            format!("it has one value for each {} here and for each {axis} in the model", a.attrs[0])
        } else if all.len() != a.reads.len() {
            format!("the loop has {} rounds, but {axis} has {} entries in the model", a.reads.len(), all.len())
        } else if let Some((k, (x, y))) = a.reads.iter().zip(all).enumerate().find(|(_, (x, y))| x != y) {
            format!("round {k} gives {} here and {} in the model", self.name(*x), self.name(*y))
        } else {
            format!("the result is {} here and {} in the model", a.elem, self.exprs.get(want).elem)
        })
    }
}

/// The instruction of an expression that no model has: a value for each entry of an axis.
pub(super) const STACK: &str = "stack";
