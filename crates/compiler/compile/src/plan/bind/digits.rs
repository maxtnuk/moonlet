use super::{Binder, Pieces};
use crate::error::Res;
use crate::placement::{LevelRef, LineKind};
use crate::plan::table::{AxisId, DigitId, FunctionId, LevelId, ValueId};
use crate::plan::{DigitInfo, Division, Layers, Plan};
use moonlet::{codes, Part};
use moonlet_logical::{Help, Ident, Pos, Words};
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
            if Part::new(cuts.len()).is_none() {
                let name = self.plan.levels[l].name.clone();
                let _: Res<()> = self.fail(last, format!("`{name} {count}` is used in {} parts, and the IR has only 26 names for them", cuts.len() + 1), "divide the axes over two levels");
                continue;
            }
            let mut outer = count;
            for (k, step) in cuts.iter().map(|c| c.0).chain([1]).enumerate() {
                // a level with one element distinguishes nothing
                if outer / step > 1 {
                    self.plan.digits.add(DigitInfo { level: l, part: Part::new(k).filter(|_| part), count: outer / step, step });
                }
                outer = step;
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
                    let made = Division { digits, pieces: d.pieces, pos: d.pos, line: d.line, padded: d.padded };
                    match input {
                        Some(v) => self.plan.functions[FunctionId::FIRST].values[v].own.push((d.axis, made)),
                        None => self.plan.axes[d.axis].division = Some(made),
                    }
                }
            }
            self.divided.push(d);
        }
    }

    /// The digits that the line divides over, outermost first.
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
                let _: Res<()> = self.fail(axis.pos, format!("the order for `{axis}` is there twice"), "");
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
            return self.fail(levels[k].pos, format!("the level `{}` is there twice", levels[k].name), "");
        }
        let level = |plan: &Plan, d: DigitId| plan.digits[d].level;
        let first = FunctionId::FIRST;
        let mut have: Vec<Vec<DigitId>> = self.plan.axes[a].division.iter().map(|d| d.digits.clone()).collect();
        have.extend(self.plan.functions[first].values.iter().flat_map(|v| &v.own).filter(|(x, _)| *x == a).map(|(_, d)| d.digits.clone()));
        let of = |plan: &Plan, digits: &[DigitId]| digits.iter().map(|d| level(plan, *d)).collect::<BTreeSet<LevelId>>();
        let fits = |plan: &Plan, digits: &[DigitId]| of(plan, digits) == want.iter().copied().collect();
        if have.is_empty() {
            return self.fail(axis.pos, format!("no line divides `{axis}`"), {
                let mut outer_first: Vec<_> = want.iter().zip(levels).collect();
                outer_first.sort_by_key(|(id, _)| **id);
                Help::from("add a line such as ").with(Words::line(join(outer_first.iter().map(|(_, l)| *l), ","), axis.as_str()))
            });
        }
        if !have.iter().any(|d| fits(&self.plan, d)) {
            let is: Vec<&str> = of(&self.plan, &have[0]).into_iter().map(|l| self.plan.levels[l].name.as_str()).collect();
            let message = format!("`{axis}` is divided over {}, so the order has to name each of these once", if is.is_empty() { "nothing".to_string() } else { codes(is) });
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
        let mut found: Vec<(Pos, String, Help)> = vec![];
        let mut seen: BTreeSet<(AxisId, AxisId)> = BTreeSet::new();
        let shared = |a: &[DigitId], b: &[DigitId]| a.iter().any(|d| b.contains(d));
        let at = |axis: AxisId, input: Option<ValueId>| {
            let of = |i| self.divided.iter().find(|d| d.axis == axis && d.input == i).map(|d| d.pos);
            of(input).filter(|_| input.is_some()).or(of(None)).unwrap_or_default()
        };
        let name = |a: AxisId| self.plan.axes[a].name.as_str();
        let levels = |a: AxisId, b: AxisId| {
            let all: BTreeSet<LevelId> = self.divided.iter().filter(|d| d.axis == a || d.axis == b).flat_map(|d| d.levels.iter().copied()).collect();
            join(self.plan.level_refs(&all.into_iter().collect::<Vec<_>>()), ",")
        };
        if let Some(l) = &self.plan.layers {
            for d in self.divided.iter().filter(|d| d.axis != l.axis && shared(&self.digits_of(d), &l.digits)) {
                let pos = if d.pos.byte() > at(l.axis, None).byte() { d.pos } else { at(l.axis, None) };
                let message = format!("`{}` is divided over the same devices as the layers of `{}`", name(d.axis), name(l.axis));
                found.push((pos, message, "every layer is only on some of these devices, so they cannot hold pieces of the same value".into()));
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
                        let message = format!("`{}` has the axes `{}` and `{}`, and both are divided over the same devices", v.path, name(earlier), name(later));
                        found.push((at(later, input), message, Help::from("divide the devices among them, as in ").with(Words::line(levels(earlier, later), format!("({} · {})", name(earlier), name(later))))));
                    }
                }
            }
        }
        for (pos, message, help) in found {
            let _: Res<()> = self.fail(pos, message, help);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::passes::testing::{context, plan};
    use crate::plan::table::Id;
    use test_case::test_case;

    /// Of 2 nodes: the parts of the levels as `count, step`, where the digit of element `k` is `k / step % count`, and the parts
    /// that each axis is divided over.
    #[test_case(8, "chip: t" => "0: node 2, 1; 1: chip 8, 1 | t [1]"; "a level as a whole")]
    #[test_case(8, "chip: (t:4 · h)" => "0: node 2, 1; 1: chip 4, 2; 2: chip 2, 1 | t [1], h [2]"; "two axes over one level")]
    #[test_case(8, "node,chip: (t:4 · h)" => "0: node 2, 1; 1: chip 2, 4; 2: chip 4, 1 | t [0, 1], h [2]"; "an axis over a level and a part of the next")]
    #[test_case(8, "chip: (t:2 · h:4)\n  node,chip: (u:4 · k)" => "0: node 2, 1; 1: chip 2, 4; 2: chip 4, 1 | t [1], h [2], u [0, 1], k [2]"; "a part that two lines use")]
    #[test_case(8, "node,chip: t\n  t → (chip·node)" => "0: node 2, 1; 1: chip 8, 1 | t [1, 0]"; "the inner level counts most")]
    #[test_case(24, "chip: (t:6 · h:4)\n  node,chip: (u:4 · k:12)" => "0: node 2, 1; 1: chip 2, 12; 2: chip 3, 4; 3: chip 4, 1 | t [1, 2], h [3], u [0, 1], k [2, 3]"; "cut by one line, and further by the next")]
    fn parts_of_levels(chips: usize, lines: &str) -> String {
        let p = plan(&context(2, chips, &format!("  {lines}")), "f(x : {t:16, h:16}, y : {u:16, k:16}):\n  return silu(x), silu(y)\n");
        let digits: Vec<String> = p.digits.ids().map(|d| format!("{}: {} {}, {}", d.index(), p.levels[p.digits[d].level].name, p.digits[d].count, p.digits[d].step)).collect();
        let axes: Vec<String> = p.axes.ids().filter_map(|a| Some(format!("{} {:?}", p.axes[a].name, p.axes[a].division.as_ref()?.digits.iter().map(|d| d.index()).collect::<Vec<_>>()))).collect();
        format!("{} | {}", digits.join("; "), axes.join(", "))
    }
}
