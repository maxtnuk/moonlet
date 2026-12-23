//! The collectives that are always there.

use super::{AttrKind, Collective, Def, Instruction, Kind, Op, Party, Syntax};
use crate::types::{BinaryName, Digit, Instr, Name, Type};
use crate::rule::Rule;
use crate::verify::{join, same_set, Expected, Levels, Line, State, Transfer};
use std::collections::{BTreeMap, HashMap, HashSet};

struct AllReduce(Syntax);
struct SwitchReduce(Syntax);
struct AllGather(Syntax);
struct Scatter(Syntax);
struct Broadcast(Syntax);

pub(super) fn all() -> Vec<Def> {
    use AttrKind::{Axis, Level, LevelOrStage, Number, Order, ReduceOp};
    let on = |name| Syntax::names(name, 1).attr("group", Level);
    vec![
        AllReduce(Syntax::names("all_reduce", 1).attr("group", LevelOrStage).attr("op", ReduceOp)).into(),
        SwitchReduce(on("switch_reduce").attr("op", ReduceOp)).into(),
        AllGather(on("all_gather").attr("axis", Axis).attr_under(Some(Rule::AG4), "order", Order)).into(),
        Scatter(on("scatter").attr("root", Number).attr("axis", Axis).attr("order", Order)).into(),
        Broadcast(on("broadcast").attr("root", Number)).into(),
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
        let (ins, Some((level, sets))) = (line.instr(), line.instr().op.stage()) else { return };
        let mut listed = HashSet::new();
        if let Some(d) = sets.iter().flatten().find(|d| !listed.insert(**d)) {
            t.bad(Rule::AR5, format!("a stage must list each device once, so that it is clear with whom it adds, but device {d} is there twice"));
            return;
        }
        let Some(x) = line.input(0) else { return };
        if same_set(&State::of(x).partial, &State::of(&ins.out.ty).partial) {
            let next = |r: &&Instr| r.op.stage().is_some_and(|(l, _)| l == level);
            let what = format!("the next stage, all_reduce group={level}[…], must read {}, which is still +{level}", ins.out.name);
            if !line.readers(&ins.out.name).any(|r| next(&r)) {
                t.bad(Rule::AR4, what);
            } else if let Some(r) = line.readers(&ins.out.name).find(|r| !next(r)) {
                t.bad(Rule::AR4, format!("{what}, and nothing else may, but {} does: some shares are added already", r.id));
            } else if line.yielded(&ins.out.name) {
                t.bad(Rule::AR4, format!("{what}, and nothing else may, but the body yields it: some shares are added already"));
            }
            return;
        }
        if replicated(line, x, level).is_some_and(|d| !d.is_empty()) {
            return; // L9
        }
        let chain = stages(line);
        let have = shares(&chain, chain.iter().copied().flatten().flatten().map(|d| (*d, *d)));
        let mut wrong: Vec<_> = have.iter().filter(|(_, h)| h.len() != have.len() || h.values().any(|n| *n != 1)).map(|(d, _)| *d).collect();
        wrong.sort_unstable();
        if let Some(d) = wrong.first() {
            let h = have[d].iter().map(|(d, n)| format!("device {d} × {n}"));
            t.bad(Rule::AR5, format!("after all stages, each of the {} devices listed must contribute exactly once, but device {d} has {}", have.len(), join(h)));
        }
    }

    /// L7 · L8 · L9.
    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        let op = &line.instr().op;
        op.level().into_iter().for_each(|l| line.inner_first(l, t));
        let Some((level, sets)) = op.stage() else { return };
        let last = State::of(&line.instr().out.ty).partial.iter().all(|d| d.level != *level);
        let n = line.levels().level(level).map_or(0, |l| l.count);
        if let Some(d) = sets.iter().flatten().find(|d| **d >= n) {
            t.bad(Rule::L7, format!("numbers in stage groups must be below the count of {level}, {n}, found {d}"));
        }
        if let Some((k, devices)) = line.stage_through(level, sets) {
            let set = sets[k].iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
            let on = if devices == sets[k] { String::new() } else { format!(" (on the devices {})", join(devices)) };
            t.open(Rule::L10, format!("{} links do not join the group {{{set}}} of {level} among themselves{on}: what it sends goes through other devices", line.binary()));
        }
        if last {
            let seen: HashSet<usize> = stages(line).into_iter().flatten().flatten().copied().collect();
            let missing: Vec<_> = (0..n).filter(|d| !seen.contains(d)).collect();
            if missing.is_empty() {
                parts_once(line, level, n, t);
            } else {
                t.bad(Rule::L7, format!("stage groups must contain all devices of {level}, {n} in number; missing {}", join(missing)));
            }
        }
    }
}

/// The digits of `level` over which `x` is not a partial sum, if it is one over others. `None` if the level does not exist.
fn replicated(line: &Line, x: &Type, level: &Name) -> Option<Vec<Digit>> {
    let partial = partial(x, level);
    let parts = &line.levels().level(level)?.parts;
    let digits = parts.iter().map(|n| Digit { level: level.clone(), part: Some(*n) });
    Some(if partial.iter().any(|d| d.part.is_none()) { vec![] } else { digits.filter(|d| !partial.contains(d)).collect() })
}

/// L9, after the last stage. If only some digits of a level are partial, devices that differ in the other ones hold the same part of
/// the sum. So the parts are counted, and not the devices.
fn parts_once(line: &Line, level: &Name, n: usize, t: &mut Transfer) {
    let (Some(x), Some(l)) = (line.input(0), line.levels().level(level)) else { return };
    let Some(same) = replicated(line, x, level).filter(|d| !d.is_empty()) else { return };
    if n == 0 || l.parts.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) != Some(n) {
        return; // SP1
    }
    let (partial, owner) = (partial(x, level), &x.owner);
    // the index of a device on every digit, most significant first
    let index = |device: usize| {
        let mut step = n;
        l.parts.iter().map(move |p| {
            step /= p;
            (Digit { level: level.clone(), part: Some(*p) }, device / step % p, *p)
        })
    };
    let part = |device| index(device).filter(|(d, _, _)| partial.contains(d)).fold(0, |k, (_, i, n)| k * n + i);
    let holds = |device| index(device).all(|(d, i, _)| owner.iter().all(|c| c.digit != d || c.index == i));
    let count = part(n - 1) + 1;
    // what a device without the value would add is not a part
    let have = shares(&stages(line), (0..n).map(|d| (d, if holds(d) { part(d) } else { count })));
    let right = |h: &BTreeMap<usize, u64>| h.len() == count && h.iter().all(|(k, n)| *k < count && *n == 1);
    if let Some(d) = (0..n).find(|d| holds(*d) && !right(&have[d])) {
        let h = have[&d].iter().map(|(k, n)| if *k < count { format!("part {k} × {n}") } else { format!("{n} × nothing, from devices without the value") });
        t.bad(
            Rule::L9,
            format!("{level} is partial only over {}, so devices that differ in {} hold the same one of its {count} parts. After all stages every device must have each part exactly once, but device {d} has {}", join(&partial), join(&same), join(h)),
        );
    }
}

/// What every device has after the stages of `chain`: how many times it has each share. `start` is the share of each device.
fn shares(chain: &[&[Vec<usize>]], start: impl Iterator<Item = (usize, usize)>) -> HashMap<usize, BTreeMap<usize, u64>> {
    let mut have: HashMap<_, _> = start.map(|(d, share)| (d, BTreeMap::from([(share, 1u64)]))).collect();
    for sets in chain {
        let old = have.clone();
        for set in *sets {
            let mut sum = BTreeMap::new();
            for (share, n) in set.iter().filter_map(|d| old.get(d)).flatten() {
                let s: &mut u64 = sum.entry(*share).or_default();
                *s = s.saturating_add(*n);
            }
            for d in set {
                have.insert(*d, sum.clone());
            }
        }
    }
    have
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
        } else if hit.len() == 1 && sorted != *order {
            t.bad(Rule::AG5, format!("an order that gathers a single digit must be in number order, found {order:?}"));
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

    /// AG5 for several digits: every piece must get the place that the type gives it.
    fn check(&self, line: &Line, t: &mut Transfer) {
        let op = &line.instr().op;
        let (Some((level, axis)), Some(order), Some(x)) = (level_and_axis(op), op.order(), line.input(0)) else { return };
        let digits = split_in(x, axis, level);
        let mut found = order.to_vec();
        found.sort_unstable();
        if digits.len() < 2 || !found.into_iter().eq(0..order.len()) {
            return; // AG4
        }
        // if it cannot be said, a digit is not in the split line (L1), or the length is wrong (L6)
        if let Some(want) = holders(line.levels(), level, &digits).filter(|w| w.len() == order.len() && w != order) {
            t.bad(Rule::AG5, format!("the pieces are numbered by {} in this order, so piece k is on the devices {want:?} of the group, found {order:?}", join(&digits)));
        }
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

/// For every piece of an axis split over `digits` of a level, the number within the group of the device that has it. The devices
/// of a group are counted by their numbers, so by the digits in the order of the split line.
fn holders(levels: &Levels, level: &Name, digits: &[Digit]) -> Option<Vec<usize>> {
    let parts = &levels.level(level)?.parts;
    // place in the split line and count
    let digits = digits.iter().map(|d| Some((parts.iter().position(|p| Some(*p) == d.part)?, d.part?))).collect::<Option<Vec<_>>>()?;
    // how far the number of the device goes up with one step of a digit
    let step = |place: usize| digits.iter().filter(|(p, _)| *p > place).map(|(_, n)| n).product::<usize>();
    let mut all = vec![0];
    for (place, n) in &digits {
        all = all.iter().flat_map(|d| (0..*n).map(move |i| d + i * step(*place))).collect();
    }
    Some(all)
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
