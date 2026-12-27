use super::names::{named, Series};
use super::rounds::Rounds;
use crate::divided::{Body, Divided, Gathering, Repeat, Step};
use crate::error::{LowerError, Mistake};
use crate::pass::Context;
use crate::plan::Plan;
use crate::plan::links::Stage;
use crate::plan::shape::{Shape, local};
use crate::plan::table::{AxisId, DigitId, FunctionId, LevelId, ValueId};
use moonlet::ops::{Instructions, Kind};
use moonlet::verify::Levels;
use moonlet::{Attr, BinaryName, Name, Op, Operand, ReduceGroup, ReduceOp, ReduceOrder, Type, ValueName};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Source {
    Input(ValueId),
    /// A line of the template, and which of its results.
    Line(usize, usize),
    /// The result of the last layer of a repeated function.
    Last(FunctionId),
    /// A result of a function that is always a loop, by its place in [`Rounds::outs`].
    Result(FunctionId, usize),
    /// Inside of a function that is always a loop: the number of the round, and one of [`Rounds::ones`].
    Count,
    Ones(usize),
}

/// An instruction, with names that do not say the layer yet.
#[derive(Debug)]
pub(super) struct Line {
    pub(super) binary: BinaryName,
    /// Counted from 1 in each series of the function.
    pub(super) id: (Series, usize),
    pub(super) op: Op,
    pub(super) reads: Vec<Source>,
    pub(super) makes: Vec<(ValueName, Type)>,
}

#[derive(Debug)]
pub(super) struct Template {
    pub(super) lines: Vec<Line>,
    /// (number of lines before it, repeated function)
    pub(super) calls: Vec<(usize, FunctionId)>,
    /// What is around each function that is always a loop.
    pub(super) rounds: HashMap<FunctionId, Rounds>,
    /// The returned values, in the order of the model. For a function that is always a loop: what a round yields.
    pub(super) returned: Vec<Source>,
    /// For each line, the group of devices that has it. Only read for the function that is placed.
    pub(super) groups: Vec<Option<usize>>,
    /// Where each value of the function comes from, for the instructions of the functions that it calls.
    pub(super) from: HashMap<ValueId, Source>,
}

impl Template {
    pub(super) fn of(cx: &Context, ir: &Divided, levels: &Levels, f: FunctionId) -> Result<Template, Box<Mistake>> {
        let from = ir.plan.functions[f].values.ids().map(|v| (v, Source::Input(v))).collect();
        let mut d = Draft { cx, ir, levels, plan: &ir.plan, body: &ir.bodies[f], call: ir.repeats().find(|r| r.function == f && r.always), lines: vec![], calls: vec![], rounds: HashMap::new(), groups: vec![], from, counts: HashMap::new() };
        let of_function = |e: LowerError| Box::new(Mistake::at(&ir.function(f).site, e.to_string()));
        d.call.map_or(Ok(()), |r| d.look_up(r)).map_err(of_function)?;
        for (k, s) in d.body.steps.iter().enumerate() {
            d.step(s).map_err(|e| Box::new(Mistake::at(&ir.origin(f, k).site, e.to_string())))?;
        }
        d.whole().map_err(of_function)
    }

    pub(super) fn passed_on(&self) -> Source {
        self.returned[0]
    }
}

pub(super) struct Draft<'a> {
    pub(super) cx: &'a Context,
    pub(super) ir: &'a Divided,
    pub(super) levels: &'a Levels,
    pub(super) plan: &'a Plan,
    pub(super) body: &'a Body,
    /// The call of this function, if it is always a loop.
    call: Option<&'a Repeat>,
    pub(super) lines: Vec<Line>,
    calls: Vec<(usize, FunctionId)>,
    pub(super) rounds: HashMap<FunctionId, Rounds>,
    groups: Vec<Option<usize>>,
    /// Where the newest form of each value comes from: first the partial sum, then the whole one.
    pub(super) from: HashMap<ValueId, Source>,
    counts: HashMap<Series, usize>,
}

/// One instruction of a sum over several levels, or over a level in stages.
struct Reduction<'a> {
    level: LevelId,
    /// The link of the stage. `None` without stages: then the instruction has only one link to choose.
    link: Option<&'a Name>,
    group: ReduceGroup,
    /// Whether it is the first instruction of its level.
    starts: bool,
    /// Whether it is the last instruction of its level.
    ends: bool,
}

impl Draft<'_> {
    pub(super) fn count(&mut self, s: Series) -> (Series, usize) {
        let n = self.counts.entry(s).or_default();
        *n += 1;
        (s, *n)
    }

    fn step(&mut self, s: &Step) -> Result<(), LowerError> {
        let made = match s {
            Step::Compute { op, reads, makes, .. } => {
                self.compute(op, reads, makes)?;
                makes[0].0
            }
            Step::Pad { from, makes } => {
                self.pad(*from, *makes)?;
                *makes
            }
            Step::Gather { from, makes, how, .. } => {
                self.from.insert(*makes, self.from[from]);
                let y = &self.body.values[*makes];
                let trimmed = |k: usize| y.suffix.as_ref().map_or(format!("t{k}"), |s| format!("{s}_t{k}"));
                self.gather(*makes, self.body.values[*from].shape.clone(), how, y.named(None), &trimmed)?;
                *makes
            }
            Step::Repeat(r) => {
                if r.always {
                    self.before_rounds(r)?;
                } else {
                    self.from.insert(r.makes[0], Source::Last(r.function));
                }
                self.calls.push((self.lines.len(), r.function));
                r.makes[0]
            }
        };
        self.groups.resize(self.lines.len(), self.body.values[made].place.group);
        Ok(())
    }

    fn pad(&mut self, from: ValueId, makes: ValueId) -> Result<(), LowerError> {
        let (x, y) = (&self.body.values[from], &self.body.values[makes]);
        let suffix = y.suffix.as_ref().map_or(String::new(), |s| s.to_string());
        self.from.insert(makes, self.from[&from]);
        for p in self.plan.paddings(&x.shape, &y.shape, &suffix) {
            let id = self.count(Series::Pad);
            let op = self.op(makes, "pad", p.attrs)?;
            self.push(makes, self.levels.leaf.clone(), op, id, (named(&x.name, Some(&p.suffix)), p.ty));
        }
        Ok(())
    }

    fn compute(&mut self, op: &Op, reads: &[ValueId], makes: &[(ValueId, Vec<DigitId>)]) -> Result<(), LowerError> {
        let one = |(v, partial): &(ValueId, Vec<DigitId>)| {
            let value = &self.body.values[*v];
            let suffix = if !partial.is_empty() { Some("p") } else if self.gathered(*v) { Some("s") } else { None };
            (value.named(suffix), self.plan.shape_type(&Shape { partial: partial.clone(), ..value.shape.clone() }))
        };
        let made = makes.iter().map(one).collect();
        let id = self.count(if op.mnemonic() == "matmul" { Series::Product } else { Series::Other });
        let reads = reads.iter().map(|v| self.from[v]).collect();
        let line = self.lines.len();
        self.lines.push(Line { binary: self.levels.leaf.clone(), id, op: op.clone(), reads, makes: made });
        for (k, (v, partial)) in makes.iter().enumerate() {
            self.from.insert(*v, Source::Line(line, k));
            self.reduce(*v, partial)?;
        }
        Ok(())
    }

    /// Whether `v` is gathered later. Then the whole value needs its name.
    pub(super) fn gathered(&self, v: ValueId) -> bool {
        self.body.made_whole(v).is_some()
    }

    /// `y.p`, then `y.p1` between the stages of a level, then `y.c1` between levels, and at last `y`.
    fn reduce(&mut self, v: ValueId, partial: &[DigitId]) -> Result<(), LowerError> {
        let value = &self.body.values[v];
        let mut shape = Shape { partial: partial.to_vec(), ..value.shape.clone() };
        let all = Reduction::all(self.plan, partial, &self.ir.links.reduction(self.plan, partial)?);
        let last = all.len();
        let (mut stages, mut first) = (0, 0);
        for (k, r) in all.into_iter().enumerate() {
            let id = self.count(Series::Reduce);
            if r.starts {
                first = id.1;
            }
            let suffix = if !r.ends {
                stages += 1;
                Some(format!("p{stages}"))
            } else {
                shape.partial.retain(|d| self.plan.digits[*d].level != r.level);
                if k + 1 < last { Some(format!("c{first}")) } else { self.gathered(v).then(|| "s".to_string()) }
            };
            let makes = (value.named(suffix.as_deref()), self.plan.shape_type(&shape));
            let devices = match &r.group {
                ReduceGroup::Stage { sets, .. } => sets.iter().map(Vec::len).max().unwrap_or(1),
                ReduceGroup::Level { .. } => self.plan.pieces(partial.iter().filter(|d| self.plan.digits[**d].level == r.level)),
            };
            let attrs = vec![Attr::Group(r.group), Attr::ReduceOp(ReduceOp::Sum), Attr::ReduceOrder(ReduceOrder::up(devices))];
            let op = self.op(v, "all_reduce", attrs)?;
            self.push(v, self.link(&op, r.link)?, op, id, makes);
        }
        Ok(())
    }

    /// The values that are returned have to be whole: they are gathered, and lose their padding.
    fn whole(mut self) -> Result<Template, LowerError> {
        // whoever reads a returned value too does not wait until it is whole
        let from = self.from.clone();
        let b = self.body;
        for r in &b.returned {
            let value = &b.values[r.value];
            self.gather(r.value, value.shape.clone(), &r.how, r.name.clone(), &|k| format!("t{k}"))?;
            self.groups.resize(self.lines.len(), value.place.group);
        }
        let mut returned: Vec<Source> = b.returned.iter().map(|r| self.from[&r.value]).collect();
        if let Some(r) = self.call {
            returned = self.yields(r, &returned)?;
        }
        Ok(Template { lines: self.lines, calls: self.calls, rounds: self.rounds, returned, groups: self.groups, from })
    }

    /// The last line makes `result`; those before it `y.g1`, with the number of the instruction, and `trimmed`, with the number of the axis.
    fn gather(&mut self, v: ValueId, mut shape: Shape, how: &Gathering, result: ValueName, trimmed: &dyn Fn(usize) -> String) -> Result<(), LowerError> {
        let plan = self.plan;
        let name = &self.body.values[v].name;
        for (k, (level, a)) in how.levels.iter().enumerate() {
            let digits: Vec<DigitId> = shape.axis(*a).iter().flat_map(|x| &x.digits).copied().filter(|d| plan.digits[*d].level == *level).collect();
            let devices = shape.join(plan, *level, *a);
            if let Some(to) = how.again(*level, *a) {
                shape.axes.iter_mut().filter(|x| x.axis == to).for_each(|x| x.digits.extend(&digits));
            }
            let (group, axis, order) = (Attr::Group(plan.reduce_group(*level, &digits)), |a: AxisId| Attr::Axis(plan.axes[a].name.clone()), Attr::Order((0..devices).collect()));
            let (series, name_of, between, attrs) = match how.again(*level, *a) {
                Some(to) => (Series::Exchange, "all_to_all", "x", vec![group, axis(*a), axis(to), order]),
                None => (Series::Gather, "all_gather", "g", vec![group, axis(*a), order]),
            };
            let id = self.count(series);
            let last = k + 1 == how.levels.len() && how.trimmed.is_empty();
            // each series counts for itself, so ag1 and aa1 can both make a part of one value
            let name = if last { result.clone() } else { named(name, Some(&format!("{between}{}", id.1))) };
            let op = self.op(v, name_of, attrs)?;
            self.push(v, self.link(&op, None)?, op, id, (name, plan.shape_type(&shape)));
        }
        for (k, a) in how.trimmed.iter().enumerate() {
            shape.axes.iter_mut().filter(|x| x.axis == *a).for_each(|x| x.padded = None);
            let name = if k + 1 == how.trimmed.len() { result.clone() } else { named(name, Some(&trimmed(k + 1))) };
            let id = self.count(Series::Trim);
            let op = self.op(v, "trim", vec![Attr::Axis(plan.axes[*a].name.clone())])?;
            self.push(v, self.levels.leaf.clone(), op, id, (name, plan.shape_type(&shape)));
        }
        Ok(())
    }

    /// The instruction says which links can execute it; `link` is one of them, if there is a choice.
    fn link(&self, op: &Op, link: Option<&Name>) -> Result<BinaryName, LowerError> {
        let binary = match op.kind() {
            Kind::Collective(c) => c.allowed_binaries(op, self.levels).into_iter().find(|b| link.is_none_or(|l| l.as_str() == b.as_str())).cloned(),
            _ => None,
        };
        binary.ok_or_else(|| LowerError::NoLink { line: op.to_string() })
    }

    /// The instruction `name`, which reads the newest form of `v`.
    fn op(&self, v: ValueId, name: &str, attrs: Vec<Attr>) -> Result<Op, LowerError> {
        let x = match self.from[&v] {
            Source::Line(l, k) => self.lines[l].makes[k].0.clone(),
            // the linker gives the name of what is not made here
            _ => local(&self.body.values[v].name),
        };
        bare(&self.cx.instructions, name, x, attrs)
    }

    fn push(&mut self, v: ValueId, binary: BinaryName, op: Op, id: (Series, usize), makes: (ValueName, Type)) {
        let reads = vec![self.from[&v]];
        self.from.insert(v, Source::Line(self.lines.len(), 0));
        self.lines.push(Line { binary, id, op, reads, makes: vec![makes] });
    }
}

impl<'a> Reduction<'a> {
    /// The instructions of a sum: one for each level, or for each stage of a level.
    fn all(plan: &Plan, partial: &[DigitId], order: &[(LevelId, &'a [Stage])]) -> Vec<Reduction<'a>> {
        let mut all = vec![];
        for (l, stages) in order {
            let level = plan.levels[*l].name.clone();
            if stages.is_empty() {
                all.push(Reduction { level: *l, link: None, group: plan.reduce_group(*l, partial), starts: true, ends: true });
                continue;
            }
            for (n, s) in stages.iter().enumerate() {
                let group = ReduceGroup::Stage { level: level.clone(), sets: s.groups.clone() };
                all.push(Reduction { level: *l, link: Some(&s.link), group, starts: n == 0, ends: n + 1 == stages.len() });
            }
        }
        all
    }
}

impl Shape {
    /// Joins the pieces of `axis` over `level`, and gives their number.
    fn join(&mut self, plan: &Plan, level: LevelId, axis: AxisId) -> usize {
        let here = |d: &DigitId| plan.digits[*d].level == level;
        let Some(x) = self.axes.iter_mut().find(|x| x.axis == axis) else { return 1 };
        let devices = plan.pieces(x.digits.iter().filter(|d| here(d)));
        x.digits.retain(|d| !here(d));
        devices
    }
}

/// The instruction `name` that reads `x`, without axes in brackets.
fn bare(known: &Instructions, name: &str, x: ValueName, attrs: Vec<Attr>) -> Result<Op, LowerError> {
    let def = known.find(name).ok_or_else(|| LowerError::NoInstruction { name: name.to_string() })?;
    Ok(Op::of(def, vec![Operand { value: x, axes: vec![] }], attrs)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, plan, shape};
    use crate::plan::table::Id;
    use test_case::test_case;

    fn two_levels() -> Plan {
        plan(&context(2, 4, "  node,chip: h"), "f(x : {h:8}):\n  return x\n")
    }

    /// `starts` and `ends` say which of the instructions belong to one level.
    #[test]
    fn stages_and_levels() {
        let p = two_levels();
        let stage = |link: &str| Stage { link: Name::new(link).unwrap(), bw: "1".parse().unwrap(), groups: vec![vec![0, 1]] };
        let digits: Vec<DigitId> = p.digits.ids().collect();
        let stages = [stage("fast"), stage("middle"), stage("slow")];
        let all = Reduction::all(&p, &digits, &[(LevelId::new(1), &stages), (LevelId::new(0), &[])]);
        let of: Vec<_> = all.iter().map(|r| (r.level.index(), r.link.map(|l| l.as_str()), r.starts, r.ends)).collect();
        assert_eq!(of, [(1, Some("fast"), true, false), (1, Some("middle"), false, false), (1, Some("slow"), false, true), (0, None, true, true)]);
        assert_eq!(all[3].group, ReduceGroup::Level { level: Name::new("node").unwrap(), parts: vec![] });
        assert!(Reduction::all(&p, &digits, &[]).is_empty());
    }

    #[test_case(1, 4, &[0]; "the chips of a node")]
    #[test_case(0, 2, &[1]; "the nodes")]
    fn pieces_that_are_joined(level: usize, devices: usize, left: &[usize]) {
        let p = two_levels();
        let mut s = shape(vec![extent(&p, "h", &[0, 1], None)]);
        let axis = s.axes[0].axis;
        assert_eq!(s.join(&p, LevelId::new(level), axis), devices);
        assert_eq!(s, shape(vec![extent(&p, "h", left, None)]));
        // there is nothing more to join
        assert_eq!(s.join(&p, LevelId::new(level), axis), 1);
    }

    #[test]
    fn instructions_that_are_not_there() {
        let e = bare(&Instructions::standard(), "nothing", local(&Name::new("x").unwrap()), vec![]).unwrap_err();
        assert_eq!(e.to_string(), "there is no instruction `nothing`");
    }
}
