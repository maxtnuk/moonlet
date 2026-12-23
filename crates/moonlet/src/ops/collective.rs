//! The collectives that are always there.

use super::for_tools::{ForTools, MOVED};
use super::{AttrKind, Collective, Def, Instruction, Kind, Op, Party, Syntax};
use crate::types::{BinaryName, Digit, Instr, Name, Type};
use crate::dtype::Precision;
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
        let partial = op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l));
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
            return;
        }
        let listed: BTreeMap<usize, usize> = have.keys().map(|d| (*d, *d)).collect();
        same_sums(x, &chain, &listed, "devices", Rule::AR5, t);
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
    let partial = State::of(x).partial_over(level);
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
    let (partial, owner) = (State::of(x).partial_over(level), &x.owner);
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
        return;
    }
    let held = (0..n).filter(|d| holds(*d)).map(|d| (d, part(d))).collect();
    same_sums(x, &stages(line), &held, "parts", Rule::L9, t);
}

/// How a device has made what it holds. The numbers are those of other steps in [`Sums`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    /// What a device has before the first stage.
    Share(usize),
    /// The smaller number is first, because `a + b` has the bits of `b + a`.
    Add(usize, usize),
    /// After every stage.
    Rounded(usize),
}

/// Every step once, so that two sums are made in the same way exactly if they have the same number.
#[derive(Default)]
struct Sums {
    numbers: HashMap<Step, usize>,
    steps: Vec<Step>,
}

impl Sums {
    fn number(&mut self, s: Step) -> usize {
        *self.numbers.entry(s).or_insert_with(|| {
            self.steps.push(s);
            self.steps.len() - 1
        })
    }

    /// What the devices of a set have together: the first and the second, then the third, and so on.
    fn sum(&mut self, set: &[usize]) -> Option<usize> {
        let whole = set.iter().copied().reduce(|a, b| self.number(Step::Add(a.min(b), a.max(b))))?;
        Some(if set.len() > 1 { self.number(Step::Rounded(whole)) } else { whole })
    }

    /// `(0 + 5) + (1 + 2)`.
    fn show(&self, k: usize) -> String {
        let inner = |k: usize| match self.steps[k] {
            Step::Share(_) => self.show(k),
            Step::Rounded(s) if matches!(self.steps[s], Step::Share(_)) => self.show(s),
            _ => format!("({})", self.show(k)),
        };
        match self.steps[k] {
            Step::Share(d) => d.to_string(),
            Step::Rounded(s) => self.show(s),
            // what is added up so far comes first
            Step::Add(a, b) if matches!(self.steps[b], Step::Add(..)) => format!("{} + {}", inner(b), inner(a)),
            Step::Add(a, b) => format!("{} + {}", inner(a), inner(b)),
        }
    }
}

/// If a sum has more shares than this, a message does not write it out.
const SHOWN: usize = 8;

/// AR5 · L9: the devices make copies of one sum. They have the same bits only if all devices add in the same order. `share` is the
/// share of each device before the first stage, and every device must have each share once after the last one.
fn same_sums(x: &Type, chain: &[&[Vec<usize>]], share: &BTreeMap<usize, usize>, shares: &str, rule: Rule, t: &mut Transfer) {
    if x.elem.dtype.precision() == Precision::Whole {
        return; // no order changes a sum of whole numbers
    }
    let mut sums = Sums::default();
    let mut have: BTreeMap<usize, usize> = share.iter().map(|(d, s)| (*d, sums.number(Step::Share(*s)))).collect();
    let mut before = have.clone();
    for sets in chain {
        before = have.clone();
        for set in *sets {
            let parts: Vec<usize> = set.iter().filter_map(|d| before.get(d).copied()).collect();
            let Some(sum) = sums.sum(&parts) else { continue };
            have.extend(set.iter().map(|d| (*d, sum)));
        }
    }
    let Some((a, first)) = have.first_key_value() else { return };
    let Some((b, other)) = have.iter().find(|(_, s)| *s != first) else { return };
    let mut why = format!("all devices must add in the same order, or their copies differ in the last digits, but device {b} adds in another order than device {a}");
    if share.values().collect::<HashSet<_>>().len() <= SHOWN {
        why += &format!(": {} on device {b}, and {} on device {a} (the numbers are {shares})", sums.show(*other), sums.show(*first));
    }
    let last = |d: &usize| chain.last()?.iter().find(|s| s.contains(d));
    if let (Some(like), Some(set)) = (last(a), last(b)) {
        // the devices of the set in the order in which those of the other one have the same
        let to: Option<Vec<usize>> = like.iter().map(|d| set.iter().find(|e| before.get(e) == before.get(d)).copied()).collect();
        if let Some(to) = to.filter(|to| to.len() == set.len()) {
            let show = |s: &[usize]| s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
            why += &format!("; write {{{}}} instead of {{{}}}", show(&to), show(set));
        }
    }
    t.bad(rule, why);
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
        Party::Digits(op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l)))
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

    fn for_tools(&self) -> ForTools {
        MOVED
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

    fn for_tools(&self) -> ForTools {
        MOVED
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

    fn for_tools(&self) -> ForTools {
        MOVED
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

#[cfg(test)]
mod tests {
    use crate::ops::{Kind, Op};
    use crate::verify::verify_system;
    use crate::System;
    use test_case::test_case;

    /// The rules that these lines break, each with its reason.
    fn broken(top: &str, lines: &str) -> Vec<String> {
        let last = lines.trim_end().lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n  {top}\n\nprogram\n{lines}\n  return {result}\n");
        let r = verify_system(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        r.violations.iter().map(|f| format!("{} {}", f.rule, f.detail)).collect()
    }

    /// A sum over some digits of the chips, reduced in one stage.
    fn stage(split: &str, chips: usize, value: &str, sum: &str, sets: &str, out: &str) -> Vec<String> {
        let lines = format!(
            "  split chip = {split}\n  chip:ld1: load x ← ext → x : {value}\n  chip:e1: sumsq x[{}] over=t → s.p : {{}} f64 {sum}  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip[{sets}] op=sum → s : {{}} f64 {out}  after(chip:e1)",
            value[1..value.find('}').unwrap()].replace(":12", "").replace(":18", ""),
        );
        broken(&format!("level node = chip × {chips}  nvswitch"), &lines)
    }

    /// The part that a device holds is counted over two digits: 6 parts, and not 3 twice.
    #[test]
    fn a_stage_counts_parts_over_several_digits() {
        assert_eq!(stage("chip⟨2⟩ × chip⟨3⟩ × chip⟨1⟩", 6, "{t:12/(chip⟨2⟩·chip⟨3⟩)} f64 ^chip⟨1⟩", "+chip⟨2⟩ +chip⟨3⟩ ^chip⟨1⟩", "{0 1 2 3 4 5}", "^"), [""; 0]);
    }

    /// Only the even chips hold the value.
    #[test_case("{0 2 4 6}{1}{3}{5}{7}" => Vec::<String>::new(); "those that hold it, among themselves")]
    #[test_case("{0 1 2 4}{3}{5}{6}{7}" => vec!["L9 chip is partial only over chip⟨4⟩, so devices that differ in chip⟨2⟩ hold the same one of its 4 parts. After all stages every device must have each part exactly once, but device 0 has part 0 × 1 · part 1 × 1 · part 2 × 1 · 1 × nothing, from devices without the value".to_string()]; "one that does not hold it in the place of one that does")]
    fn a_stage_of_a_value_with_an_owner(sets: &str) -> Vec<String> {
        stage("chip⟨4⟩ × chip⟨2⟩", 8, "{t:12/chip⟨4⟩} f64 @chip⟨2⟩:0", "+chip⟨4⟩ @chip⟨2⟩:0", sets, "^chip⟨4⟩ @chip⟨2⟩:0")
    }

    /// 6 chips, of which 0 and 5, 1 and 2, and 3 and 4 add first. Then two groups add the three sums.
    #[test_case("f64", "{0 5}{1 2}{3 4}", "{0 1 3}{5 2 4}" => Vec::<String>::new(); "the same order")]
    #[test_case("f64", "{0 5}{2 1}{3 4}", "{0 1 3}{5 2 4}" => Vec::<String>::new(); "a first pair turned around")]
    #[test_case("f64", "{0 5}{1 2}{3 4}", "{0 1 3}{2 5 4}" => Vec::<String>::new(); "the first two of a group turned around")]
    #[test_case("i32", "{0 5}{1 2}{3 4}", "{0 1 3}{2 4 5}" => Vec::<String>::new(); "whole numbers, in another order")]
    #[test_case("f32", "{0 5}{1 2}{3 4}", "{0 1 3}{2 4 5}" => vec!["AR5 all devices must add in the same order, or their copies differ in the last digits, but device 2 adds in another order than device 0: ((1 + 2) + (3 + 4)) + (0 + 5) on device 2, and ((0 + 5) + (1 + 2)) + (3 + 4) on device 0 (the numbers are devices); write {5 2 4} instead of {2 4 5}".to_string()]; "another order")]
    fn all_devices_add_in_the_same_order(ty: &str, one: &str, two: &str) -> Vec<String> {
        broken("level node = chip × 6  nvswitch", &format!(
            "  chip:ld1: load x ← ext → x : {{t:12/chip}} {ty}\n  chip:ld2: load w ← ext → w : {{t:12/chip}} {ty}\n  chip:m1: matmul x[t/chip], w[t/chip] contract=t → s.p : {{}} {ty} +chip  after(chip:ld1, chip:ld2)\n  \
             nvswitch:ar1: all_reduce s.p group=chip[{one}] op=sum → s.p1 : {{}} {ty} +chip  after(chip:m1)\n  nvswitch:ar2: all_reduce s.p1 group=chip[{two}] op=sum → s : {{}} {ty} ^  after(nvswitch:ar1)"
        ))
    }

    /// The even and the odd chips hold the same 3 parts.
    #[test_case("{0 2 4}{1 3 5}" => Vec::<String>::new(); "the same order")]
    #[test_case("{0 2 4}{3 1 5}" => Vec::<String>::new(); "the first two turned around")]
    #[test_case("{0 2 4}{1 5 3}" => vec!["L9 all devices must add in the same order, or their copies differ in the last digits, but device 1 adds in another order than device 0: (0 + 2) + 1 on device 1, and (0 + 1) + 2 on device 0 (the numbers are parts); write {1 3 5} instead of {1 5 3}".to_string()]; "another order")]
    fn copies_of_the_parts_are_added_in_the_same_order(sets: &str) -> Vec<String> {
        stage("chip⟨3⟩ × chip⟨2⟩", 6, "{t:12/chip⟨3⟩} f64 ^chip⟨2⟩", "+chip⟨3⟩ ^chip⟨2⟩", sets, "^")
    }

    /// The even chips add in the first stage and the odd ones in the second. A device that is alone in a stage rounds nothing.
    #[test]
    fn a_device_that_is_alone_keeps_its_value() {
        let lines = "  split chip = chip⟨3⟩ × chip⟨2⟩\n  chip:ld1: load x ← ext → x : {t:12/chip⟨3⟩} f64 ^chip⟨2⟩\n  chip:e1: sumsq x[t/chip⟨3⟩] over=t → s.p : {} f64 +chip⟨3⟩ ^chip⟨2⟩  after(chip:ld1)\n  \
                     nvswitch:ar1: all_reduce s.p group=chip[{0 2 4}{1}{3}{5}] op=sum → s.p1 : {} f64 +chip⟨3⟩ ^chip⟨2⟩  after(chip:e1)\n  nvswitch:ar2: all_reduce s.p1 group=chip[{0}{2}{4}{1 3 5}] op=sum → s : {} f64 ^  after(nvswitch:ar1)";
        assert_eq!(broken("level node = chip × 6  nvswitch", lines), [""; 0]);
    }

    /// A device that does not hold the value has no copy of the sum.
    #[test]
    fn only_devices_that_hold_the_value_are_compared() {
        let sets = |odd: &str| stage("chip⟨3⟩ × chip⟨2⟩", 6, "{t:12/chip⟨3⟩} f64 @chip⟨2⟩:0", "+chip⟨3⟩ @chip⟨2⟩:0", &format!("{{0 2 4}}{odd}"), "^chip⟨3⟩ @chip⟨2⟩:0");
        assert_eq!((sets("{1 3 5}"), sets("{1}{3}{5}")), (vec![], vec![]));
    }

    /// The sum is not written out if it is long.
    #[test]
    fn a_long_sum_is_not_shown() {
        let sets = "{0 2 4 6 8 10 12 14 16}{1 5 3 7 9 11 13 15 17}";
        let found = stage("chip⟨9⟩ × chip⟨2⟩", 18, "{t:18/chip⟨9⟩} f64 ^chip⟨2⟩", "+chip⟨9⟩ ^chip⟨2⟩", sets, "^");
        assert!(matches!(&found[..], [one] if one.ends_with("than device 0; write {1 3 5 7 9 11 13 15 17} instead of {1 5 3 7 9 11 13 15 17}")), "{found:?}");
    }

    #[test]
    fn parts_are_not_counted_with_digits_that_do_not_fit() {
        let found = stage("chip⟨3⟩ × chip⟨2⟩", 8, "{t:12/chip⟨3⟩} f64 ^chip⟨2⟩", "+chip⟨3⟩ ^chip⟨2⟩", "{0 1 2 3 4 5 6 7}", "^");
        assert!(matches!(&found[..], [one] if one.starts_with("SP1 ")), "{found:?}");
    }

    #[test]
    fn a_switch_too_reduces_the_inner_level_first() {
        let lines = "  chip:ld1: load x ← ext → x : {t:12/(node·chip)} f64\n  chip:e1: sumsq x[t/(node·chip)] over=t → s.p : {} f64 +node +chip  after(chip:ld1)\n  sw.pod:nr1: switch_reduce s.p group=node op=sum → s : {} f64 ^node +chip  after(chip:e1)";
        let found = broken("level node = chip × 2  nvswitch\n  level pod = node × 2  ib", lines);
        assert_eq!(found[0], "L8 +chip is an inner level and must be reduced before node");
        assert!(matches!(&found[1..], [one] if one.starts_with("RT4 ")), "{found:?}");
    }

    #[test_case("chip⟨2⟩", "[1 0]" => "AG5"; "one digit")]
    #[test_case("chip⟨3⟩·chip⟨2⟩", "[0 0 1 2 3 4]" => "AG4"; "a device twice")]
    fn a_wrong_order_is_said_once(split: &str, order: &str) -> String {
        let (rest, out) = if split == "chip⟨2⟩" { (" ^chip⟨3⟩", "^") } else { ("", "^") };
        let lines = format!("  split chip = chip⟨3⟩ × chip⟨2⟩\n  chip:ld1: load x ← ext → x : {{t:12/{}}} f64{rest}\n  nvswitch:ag1: all_gather x group=chip axis=t order={order} → y : {{t:12}} f64 {out}  after(chip:ld1)", if split.contains('·') { format!("({split})") } else { split.to_string() });
        broken("level node = chip × 6  nvswitch", &lines).iter().map(|f| f.split_once(' ').unwrap().0).collect::<Vec<_>>().join(" ")
    }

    #[test_case("scatter x group=chip root=2 axis=t order=[0 1 2]" => Some(2); "scatter")]
    #[test_case("broadcast x group=chip root=2" => Some(2); "broadcast")]
    #[test_case("all_reduce x group=chip op=sum" => None; "all have the value")]
    fn root(op: &str) -> Option<usize> {
        let op: Op = op.parse().unwrap();
        let Kind::Collective(c) = op.kind() else { panic!("{op:?}") };
        c.root(&op)
    }
}
