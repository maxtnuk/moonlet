//! The digits that follow from all lines together, their order, and whether they clash.

use super::{Binder, Pieces};
use crate::error::Res;
use crate::placement::{LevelRef, LineKind};
use crate::plan::table::{AxisId, DigitId, FunctionId, LevelId, ValueId};
use crate::plan::{DigitInfo, Division, Layers, Plan};
use moonlet_logical::{Ident, Pos};
use moonlet_utils::text::join;
use std::collections::BTreeSet;

impl Binder<'_> {
    pub(super) fn make_digits(&mut self) {
        for l in self.plan.levels.ids() {
            let count = self.plan.levels[l].count;
            let mut cuts: Vec<(usize, Pos)> = self.cuts.iter().filter(|c| c.0 == l).map(|c| (c.1, c.2)).collect();
            cuts.sort_by_key(|c| std::cmp::Reverse(c.0));
            let part = !cuts.is_empty();
            let last = cuts.iter().map(|c| c.1).max_by_key(|p| p.byte()).unwrap_or_default();
            let (mut outer, mut parts) = (count, vec![]);
            for step in cuts.iter().map(|c| c.0).chain([1]) {
                parts.push(outer / step);
                // a level with one element distinguishes nothing
                if outer / step > 1 {
                    self.plan.digits.add(DigitInfo { level: l, part, count: outer / step, step });
                }
                outer = step;
            }
            if let Some(n) = parts.iter().enumerate().find(|(k, n)| parts[..*k].contains(n)).map(|(_, n)| *n).filter(|_| part) {
                let name = self.plan.levels[l].name.clone();
                let _: Res<()> = self.fail(last, format!("{name} {count} is used as {}. The IR has the same name for two parts of size {n}, {name}⟨{n}⟩", join(&parts, " × ")), "");
            }
        }
        if !self.errors.is_empty() {
            return;
        }
        for d in std::mem::take(&mut self.divided) {
            let digits = self.digits_of(&d);
            match (&d.blocks, d.input) {
                (Some(blocks), _) => self.plan.layers = Some(Layers { axis: d.axis, digits, blocks: blocks.clone(), line: d.line }),
                (None, input) => {
                    let made = Division { digits, pieces: d.pieces, line: d.line, padded: d.padded };
                    match input {
                        Some(v) => self.plan.functions[FunctionId::FIRST].values[v].own.push((d.axis, made)),
                        None => self.plan.axes[d.axis].division = Some(made),
                    }
                }
            }
            self.divided.push(d);
        }
    }

    /// The digits that tell the pieces apart, outermost first.
    pub(super) fn digits_of(&self, r: &Pieces) -> Vec<DigitId> {
        let mut inside = 1;
        let mut all = vec![];
        for &l in r.levels.iter().rev() {
            let of = |d: &DigitInfo| d.level == l && inside * d.step >= r.step && inside * d.step * d.count <= r.step * r.pieces;
            all.extend(self.plan.digits.ids().rev().filter(|d| of(&self.plan.digits[*d])));
            inside *= self.plan.levels[l].count;
        }
        all.reverse();
        all
    }

    pub(super) fn order_all(&mut self) {
        let mut seen: BTreeSet<AxisId> = BTreeSet::new();
        for line in &self.placement.lines {
            let LineKind::Order { axis, levels } = &line.kind else { continue };
            let Ok(a) = self.find_axis(axis) else { continue };
            if !seen.insert(a) {
                let _: Res<()> = self.fail(axis.pos, format!("the order for {axis} is there twice"), "");
                continue;
            }
            let _ = self.order(axis, a, levels);
        }
    }

    pub(super) fn order(&mut self, axis: &Ident, a: AxisId, levels: &[LevelRef]) -> Res<()> {
        let found: Vec<Res<LevelId>> = levels.iter().map(|l| self.find_level(l)).collect();
        let want: Vec<LevelId> = found.into_iter().collect::<Res<_>>()?;
        if self.layer_axes.contains(&a) {
            return self.fail(axis.pos, "blocks of layers are always numbered from the outer level to the inner one", "");
        }
        if let Some(k) = (1..want.len()).find(|k| want[..*k].contains(&want[*k])) {
            return self.fail(levels[k].pos, format!("the level {} is there twice", levels[k].name), "");
        }
        let level = |plan: &Plan, d: DigitId| plan.digits[d].level;
        let first = FunctionId::FIRST;
        let mut have: Vec<Vec<DigitId>> = self.plan.axes[a].division.iter().map(|d| d.digits.clone()).collect();
        have.extend(self.plan.functions[first].values.iter().flat_map(|v| &v.own).filter(|(x, _)| *x == a).map(|(_, d)| d.digits.clone()));
        let of = |plan: &Plan, digits: &[DigitId]| digits.iter().map(|d| level(plan, *d)).collect::<BTreeSet<LevelId>>();
        let fits = |plan: &Plan, digits: &[DigitId]| of(plan, digits) == want.iter().copied().collect();
        if have.is_empty() {
            return self.fail(axis.pos, format!("no line divides {axis}"), &{
                let mut outer_first: Vec<_> = want.iter().zip(levels).collect();
                outer_first.sort_by_key(|(id, _)| **id);
                format!("add a line such as {}: {axis}", outer_first.iter().map(|(_, l)| l.name.as_str()).collect::<Vec<_>>().join(","))
            });
        }
        if !have.iter().any(|d| fits(&self.plan, d)) {
            let is: Vec<&str> = of(&self.plan, &have[0]).into_iter().map(|l| self.plan.levels[l].name.as_str()).collect();
            let message = format!("{axis} is divided over {}, so the order has to name each of these once", if is.is_empty() { "nothing".to_string() } else { is.join(", ") });
            return self.fail(axis.pos, message, "");
        }
        // if an axis has several parts of a level, they stay together, the outer one first
        let turn = |plan: &Plan, digits: &[DigitId]| -> Vec<DigitId> { want.iter().flat_map(|l| digits.iter().copied().filter(|d| level(plan, *d) == *l)).collect() };
        if let Some(d) = self.plan.axes[a].division.clone().filter(|d| fits(&self.plan, &d.digits)) {
            self.plan.axes[a].division = Some(Division { digits: turn(&self.plan, &d.digits), ..d });
        }
        for v in self.plan.functions[first].values.ids() {
            let mut own = self.plan.functions[first].values[v].own.clone();
            for (_, d) in own.iter_mut().filter(|(x, d)| *x == a && fits(&self.plan, &d.digits)) {
                d.digits = turn(&self.plan, &d.digits);
            }
            self.plan.functions[first].values[v].own = own;
        }
        Ok(())
    }

    /// Two axes of one value cannot be divided over the same devices, and nothing can be divided over what tells layers apart.
    pub(super) fn clashes(&mut self) {
        let mut found: Vec<(Pos, String, String)> = vec![];
        let mut seen: BTreeSet<(AxisId, AxisId)> = BTreeSet::new();
        let shared = |a: &[DigitId], b: &[DigitId]| a.iter().any(|d| b.contains(d));
        let at = |axis: AxisId, input: Option<ValueId>| {
            let of = |i| self.divided.iter().find(|d| d.axis == axis && d.input == i).map(|d| d.pos);
            of(input).filter(|_| input.is_some()).or(of(None)).unwrap_or_default()
        };
        let name = |a: AxisId| self.plan.axes[a].name.as_str();
        if let Some(l) = &self.plan.layers {
            for d in self.divided.iter().filter(|d| d.axis != l.axis && shared(&self.digits_of(d), &l.digits)) {
                let pos = if d.pos.byte() > at(l.axis, None).byte() { d.pos } else { at(l.axis, None) };
                let message = format!("{} is divided over the same devices as the layers of {}", name(d.axis), name(l.axis));
                found.push((pos, message, "every layer is only on some of these devices, so they cannot hold pieces of the same value".to_string()));
            }
        }
        let first = FunctionId::FIRST;
        for f in self.plan.functions.ids() {
            for id in self.plan.functions[f].values.ids() {
                let v = &self.plan.functions[f].values[id];
                for (k, &a) in v.axes.iter().enumerate() {
                    for &b in &v.axes[..k] {
                        let (Some(x), Some(y)) = (self.plan.division(v, a), self.plan.division(v, b)) else { continue };
                        if !shared(&x.digits, &y.digits) || !seen.insert((a.min(b), a.max(b))) {
                            continue;
                        }
                        let input = (f == first).then_some(id);
                        let (earlier, later) = if at(a, input).byte() > at(b, input).byte() { (b, a) } else { (a, b) };
                        let message = format!("{} has the axes {} and {}, and both are divided over the same devices", v.path, name(earlier), name(later));
                        found.push((at(later, input), message, format!("divide the devices among them, as in chip: ({} · {})", name(earlier), name(later))));
                    }
                }
            }
        }
        for (pos, message, help) in found {
            let _: Res<()> = self.fail(pos, message, &help);
        }
    }
}
