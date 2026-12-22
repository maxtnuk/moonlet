//! The collectives that are always there.

use super::*;
use crate::rule::Rule;
use crate::verify::{join, same_set, Expected, Levels, Line, State, Transfer};
use std::collections::{HashMap, HashSet};

struct AllReduce(Syntax);
struct SwitchReduce(Syntax);
struct AllGather(Syntax);
struct Scatter(Syntax);
struct Broadcast(Syntax);

pub(super) fn all() -> Vec<Arc<dyn Instruction>> {
    use AttrKind::*;
    let on = |name| Syntax::names(name, 1).attr("group", Level);
    vec![
        Arc::new(AllReduce(Syntax::names("all_reduce", 1).attr("group", LevelOrStage).attr("op", ReduceOp))),
        Arc::new(SwitchReduce(on("switch_reduce").attr("op", ReduceOp))),
        Arc::new(AllGather(on("all_gather").attr("axis", Axis).attr_under(Some(Rule::AG4), "order", Order))),
        Arc::new(Scatter(on("scatter").attr("root", Number).attr("axis", Axis).attr("order", Order))),
        Arc::new(Broadcast(on("broadcast").attr("root", Number))),
    ]
}

/// The digits of `level` over which a value is a partial sum. Only these are reduced: if a value has only `+chip⟨4⟩` left,
/// `group=chip` works in groups of 4.
fn partial(x: &Type, level: &Name) -> Vec<Digit> {
    State::of(x).partial.into_iter().filter(|d| d.level == *level).collect()
}

/// The digits of `level` that split an axis.
fn split_in(ty: &Type, axis: &Name, level: &Name) -> Vec<Digit> {
    ty.axes.iter().filter(|a| a.name == *axis).flat_map(|a| &a.split).filter(|d| d.level == *level).cloned().collect()
}

/// The two attributes that `all_gather` and `scatter` have.
fn level_and_axis(op: &Op) -> Option<(&Name, &Name)> {
    Some((op.level()?, op.axis("axis").ok()?))
}

impl Instruction for AllReduce {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn transfer(&self, op: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let mid = State::of(made[0]);
        let last = t.reduced(mid.clone(), op.level()?)?;
        Some(if op.stage().is_some() { Expected::Stage { mid, last } } else { Expected::Exact(last) })
    }

    fn output_rule(&self) -> Rule {
        Rule::AR2
    }
}

impl Collective for AllReduce {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        let partial = op.level().map_or(vec![], |l| partial(inputs[0], l));
        match op.stage() {
            Some((level, sets)) => Party::Stage { level, sets, partial },
            None => Party::Digits(partial),
        }
    }

    fn binaries<'a>(&self, op: &Op, levels: &'a Levels) -> Vec<&'a BinaryName> {
        let Some(l) = op.level().and_then(|l| levels.level(l)) else { return vec![] };
        if op.stage().is_some() { l.stages.iter().collect() } else { vec![&l.link] }
    }

    /// AR4 · AR5.
    fn check(&self, line: &Line, t: &mut Transfer) {
        let (ins, Some((level, _))) = (line.instr(), line.instr().op.stage()) else { return };
        let more = line.input(0).is_some_and(|x| same_set(&State::of(x).partial, &State::of(&ins.out.ty).partial));
        if more {
            if !line.readers(&ins.out.name).any(|r| r.op.stage().is_some_and(|(l, _)| l == level)) {
                t.bad(Rule::AR4, format!("the next stage, all_reduce group={level}[…], must read {}, which is still +{level}", ins.out.name));
            }
            return;
        }
        // shares added so far, per device: (device, times)
        let chain = stages(line);
        let mut have: HashMap<usize, HashMap<usize, u64>> = chain.iter().copied().flatten().flatten().map(|&d| (d, HashMap::from([(d, 1)]))).collect();
        for sets in chain {
            let old = have.clone();
            for set in sets {
                let mut sum: HashMap<usize, u64> = HashMap::new();
                for (d, n) in set.iter().flat_map(|d| &old[d]) {
                    let s = sum.entry(*d).or_default();
                    *s = s.saturating_add(*n);
                }
                for d in set {
                    have.insert(*d, sum.clone());
                }
            }
        }
        let mut wrong: Vec<_> = have.iter().filter(|(_, h)| h.len() != have.len() || h.values().any(|n| *n != 1)).map(|(d, _)| *d).collect();
        wrong.sort_unstable();
        if let Some(d) = wrong.first() {
            let mut h: Vec<_> = have[d].iter().map(|(d, n)| format!("device {d} × {n}")).collect();
            h.sort();
            t.bad(Rule::AR5, format!("after all stages, each of the {} devices listed must contribute exactly once, but device {d} has {}", have.len(), join(h)));
        }
    }

    /// L7 · L8.
    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        let op = &line.instr().op;
        op.level().into_iter().for_each(|l| line.inner_first(l, t));
        let Some((level, sets)) = op.stage() else { return };
        let last = State::of(&line.instr().out.ty).partial.iter().all(|d| d.level != *level);
        let n = line.levels().level(level).map_or(0, |l| l.count);
        if let Some(d) = sets.iter().flatten().find(|d| **d >= n) {
            t.bad(Rule::L7, format!("numbers in stage groups must be below the count of {level}, {n}, found {d}"));
        }
        if last {
            let seen: HashSet<usize> = stages(line).into_iter().flatten().flatten().copied().collect();
            let missing: Vec<_> = (0..n).filter(|d| !seen.contains(d)).collect();
            if !missing.is_empty() {
                t.bad(Rule::L7, format!("stage groups must contain all devices of {level}, {n} in number; missing {}", join(missing)));
            }
        }
    }
}

/// The groups of the stages within a level that lead up to a line, first stage first.
fn stages<'a>(line: &Line<'a>) -> Vec<&'a [Vec<usize>]> {
    let (mut chain, mut seen, mut at, mut of) = (vec![], HashSet::new(), Some(line.instr()), None);
    while let Some(i) = at.filter(|i| seen.insert(std::ptr::from_ref(*i))) {
        let Some((level, sets)) = i.op.stage() else { break };
        if *of.get_or_insert(level) != level {
            break;
        }
        chain.push(sets);
        at = line.maker(&i.op.operands[0].value);
    }
    chain.reverse();
    chain
}

impl Instruction for SwitchReduce {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn transfer(&self, op: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
        t.reduced(State::of(made[0]), op.level()?).map(Expected::Exact)
    }

    fn output_rule(&self) -> Rule {
        Rule::AR2
    }
}

impl Collective for SwitchReduce {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        Party::Digits(op.level().map_or(vec![], |l| partial(inputs[0], l)))
    }

    fn binaries<'a>(&self, op: &Op, levels: &'a Levels) -> Vec<&'a BinaryName> {
        levels.switches.iter().filter(|s| Some(&s.level) == op.level()).map(|s| &s.element).collect()
    }

    /// L8.
    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

impl Instruction for AllGather {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn transfer(&self, op: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let ((level, axis), order) = (level_and_axis(op)?, op.order()?);
        let mut s = State::of(made[0]);
        let hit: Vec<Digit> = s.axis(axis).map_or(vec![], |a| a.split.iter().filter(|d| d.level == *level).cloned().collect());
        if hit.is_empty() {
            t.bad(Rule::AG1, format!("{axis} must be split over {level}: {s}"));
            return None;
        }
        for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
            if !a.split.ends_with(&hit) {
                t.bad(Rule::AG3, format!("the least significant digits are gathered first, but in {a}, {} is not at the end", join(&hit)));
            }
            a.split.retain(|d| !hit.contains(d));
        }
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(i, k)| i != *k) {
            t.bad(Rule::AG4, format!("order must contain each of 0 … {} once, found {order:?}", order.len().saturating_sub(1)));
        } else if sorted != *order {
            if hit.len() == 1 {
                t.bad(Rule::AG5, format!("an order that gathers a single digit must be in number order, found {order:?}"));
            } else {
                t.open(Rule::AG5, format!("gathers several digits ({}) with order {order:?} (SPEC 6.6)", join(&hit)));
            }
        }
        Some(Expected::Exact(s))
    }

    fn output_rule(&self) -> Rule {
        Rule::AG2
    }
}

impl Collective for AllGather {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        Party::Pieces(level_and_axis(op).map_or(vec![], |(level, axis)| split_in(inputs[0], axis, level)))
    }

    /// L6.
    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        let op = &line.instr().op;
        let (Some((level, axis)), Some(order), Some(x)) = (level_and_axis(op), op.order(), line.input(0)) else { return };
        let Some(a) = x.axes.iter().find(|a| a.name == *axis) else { return };
        let hit: Vec<_> = a.split.iter().filter(|d| d.level == *level).collect();
        if hit.is_empty() {
            return; // AG1
        }
        if let Some(n) = line.levels().product(hit).filter(|n| *n != order.len()) {
            t.bad(Rule::L6, format!("the length of order must be the number of devices in the group, {n}, found {}", order.len()));
        }
    }
}

// SPEC has no rules for the state, the order or the root of scatter and broadcast

impl Instruction for Scatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        Some(Expected::Outside("scatter"))
    }

    fn output_rule(&self) -> Rule {
        Rule::Outside
    }
}

impl Collective for Scatter {
    fn party<'a>(&self, op: &'a Op, _: &[&Type], out: &Type) -> Party<'a> {
        Party::Pieces(level_and_axis(op).map_or(vec![], |(level, axis)| split_in(out, axis, level)))
    }

    fn root(&self, op: &Op) -> Option<usize> {
        op.number("root").ok().map(|r| r as usize)
    }
}

impl Instruction for Broadcast {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
        Some(Expected::Outside("broadcast"))
    }

    fn output_rule(&self) -> Rule {
        Rule::Outside
    }
}

impl Collective for Broadcast {
    fn party<'a>(&self, op: &'a Op, _: &[&Type], _: &Type) -> Party<'a> {
        Party::Digits(op.level().map(|l| Digit { level: l.clone(), part: None }).into_iter().collect())
    }

    fn root(&self, op: &Op) -> Option<usize> {
        op.number("root").ok().map(|r| r as usize)
    }
}
