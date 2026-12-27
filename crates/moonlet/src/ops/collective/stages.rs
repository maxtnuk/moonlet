//! Sums in stages: that every device adds each share once, and all in the same order (AR5, AR6, L9).

use crate::ir::order::ReduceOrder;
use crate::rule::Rule;
use crate::types::{Digit, MarkKind, Name, Placement, Type};
use crate::verify::{join, InferredResult, Line, State};
use std::collections::{BTreeMap, HashMap, HashSet};

/// One step in the making of a sum. It names the steps that it uses by their numbers in [`Sums`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    /// What a device has before the first stage.
    Share(usize),
    /// The smaller number is first, because `a + b` has the bits of `b + a`.
    Add(usize, usize),
    /// What a group makes with `order=any`, by the numbers of the stage and of the group.
    Open(usize, usize),
    /// The sum of a group at the end of a stage. A stage adds in `f64` and rounds once, so `a + b + c` in one stage is not the same as in two.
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

    /// `None` if `order` does not fit (AR6).
    fn sum(&mut self, group: &[usize], order: &ReduceOrder) -> Option<usize> {
        let mut places = order.places()?;
        places.sort_unstable();
        if !places.iter().copied().eq(0..group.len()) {
            return None;
        }
        let whole = order.fold(&mut |k| group[k], &mut |a, b| self.number(Step::Add(a.min(b), a.max(b))))?;
        Some(self.number(Step::Rounded(whole)))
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
            Step::Open(..) => "?".to_string(),
            Step::Rounded(s) => self.show(s),
            // what is added up so far comes first
            Step::Add(a, b) if matches!(self.steps[b], Step::Add(..)) => format!("{} + {}", inner(b), inner(a)),
            Step::Add(a, b) => format!("{} + {}", inner(a), inner(b)),
        }
    }
}

/// If a sum has more shares than this, a message does not write it out.
const SHOWN: usize = 8;

impl Line<'_> {
    /// The digits of `level` over which `x` is not a partial sum, if it is one over others. `None` if the level does not exist.
    pub(super) fn replicated(&self, x: &Type, level: &Name) -> Option<Vec<Digit>> {
        let partial = State::of(x).partial_over(level);
        let digits = self.levels().level(level)?.digits();
        Some(if partial.iter().any(|d| d.part.is_none()) { vec![] } else { digits.filter(|d| !partial.contains(d)).collect() })
    }

    /// L9, after the last stage. If only some digits of a level are partial, devices that differ in the other ones hold the same part of
    /// the sum. So the parts are counted, and not the devices.
    pub(super) fn parts_once(&self, level: &Name, n: usize, t: &mut InferredResult) {
        let (Some(x), Some(l)) = (self.input(0), self.levels().level(level)) else { return };
        let Some(same) = self.replicated(x, level).filter(|d| !d.is_empty()) else { return };
        if n == 0 || l.parts.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) != Some(n) {
            return; // SP1
        }
        let (partial, owner) = (State::of(x).partial_over(level), &x.owner);
        // the index of a device on every digit, most significant first
        let index = |device: usize| {
            let mut step = n;
            l.digits().zip(&l.parts).map(move |(d, p)| {
                step /= p;
                (d, device / step % p, *p)
            })
        };
        let part = |device| index(device).filter(|(d, _, _)| partial.contains(d)).fold(0, |k, (_, i, n)| k * n + i);
        let holds = |device| index(device).all(|(d, i, _)| owner.iter().all(|c| c.digit != d || c.index == i));
        let count = part(n - 1) + 1;
        // what a device without the value would add is not a part
        let chain = Stages::of(self);
        let have = chain.shares((0..n).map(|d| (d, if holds(d) { part(d) } else { count })));
        let right = |h: &BTreeMap<usize, u64>| h.len() == count && h.iter().all(|(k, n)| *k < count && *n == 1);
        if let Some(d) = (0..n).find(|d| holds(*d) && !right(&have[d])) {
            let h = have[&d].iter().map(|(k, n)| if *k < count { format!("part {k} × {n}") } else { format!("{n} × nothing, from devices without the value") });
            t.bad(
                Rule::L9,
                format!("`{level}` is partial only over `{}`, so devices that differ in `{}` hold the same one of its {count} parts. After all stages every device must have each part exactly once, but device {d} has {}", join(&partial), join(&same), join(h)),
            );
            return;
        }
        let held = (0..n).filter(|d| holds(*d)).map(|d| (d, part(d))).collect();
        chain.same_sums(x, &held, "parts", Rule::L9, t);
    }

    /// AR6: `order` fits the groups. It is noted if `any` leaves open whether `^` is true to the last digit.
    pub(super) fn order_fits(&self, t: &mut InferredResult) {
        let op = &self.instr().op;
        let (Some(order), Some(x), Some(level)) = (op.reduce_order(), self.input(0), op.level()) else { return };
        let whole: Vec<usize>;
        let sets: Vec<&[usize]> = match op.stage() {
            // a device that is alone adds nothing
            Some((_, sets)) => {
                if let Some(s) = sets.first().filter(|s| !s.is_sorted()) {
                    let show = |s: &[usize]| s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
                    let mut up = s.clone();
                    up.sort_unstable();
                    t.bad(Rule::AR6, format!("the first group of a stage must have its devices in number order, `{{{}}}` and not `{{{}}}`; `order=` says in which order they are added", show(&up), show(s)));
                }
                let several: Vec<&[usize]> = sets.iter().map(|s| &s[..]).filter(|s| s.len() > 1).collect();
                if several.is_empty() { sets.iter().map(|s| &s[..]).take(1).collect() } else { several }
            }
            None => {
                let partial = State::of(x).partial_over(level);
                if partial.is_empty() {
                    return; // AR1
                }
                let Some(n) = self.levels().product(&partial) else { return };
                whole = (0..n).collect();
                vec![&whole]
            }
        };
        if let Some(mut places) = order.places() {
            places.sort_unstable();
            if let Some(s) = sets.iter().find(|s| !places.iter().copied().eq(0..s.len())) {
                let other = if sets.iter().any(|o| o.len() != s.len()) { "; groups of different sizes need lines of their own, or `order=any`" } else { "" };
                t.bad(Rule::AR6, format!("`order` must have {}, found `{order}`{other}", if s.len() == 1 { "the only device of a group once, `[0]`".to_string() } else { format!("each of the {} devices of a group once, 0 … {}", s.len(), s.len() - 1) }));
            }
        } else if sets.iter().any(|s| s.len() > 2) && !x.elem.is_whole_numbers() {
            let Placement::Marks(marks) = &x.placement else { return };
            // those of the level of a stage are looked at with all its stages
            let copies: Vec<Digit> = marks.iter().filter(|m| m.kind == MarkKind::Replicated && (op.stage().is_none() || m.digit.level != *level)).map(|m| m.digit.clone()).collect();
            if self.levels().product(&copies).is_some_and(|n| n > 1) {
                t.open(Rule::AR6, format!("devices that differ in `{}` add the same in groups of their own, and with `order=any` their copies can differ in the last digits", join(&copies)));
            }
        }
    }
}

/// The stages of a sum, the first one first. Each is the groups of devices and the order in which every group adds.
pub(super) struct Stages<'a>(Vec<(&'a [Vec<usize>], &'a ReduceOrder)>);

impl<'a> Stages<'a> {
    /// The stage of this line, and those before it that made what it reads.
    pub(super) fn of(line: &Line<'a>) -> Stages<'a> {
        let (mut chain, mut seen, mut at, mut of) = (vec![], HashSet::new(), Some(line.instr()), None);
        while let Some(i) = at.filter(|i| seen.insert(std::ptr::from_ref(*i))) {
            let (Some((level, sets)), Some(order)) = (i.op.stage(), i.op.reduce_order()) else { break };
            if *of.get_or_insert(level) != level {
                break;
            }
            chain.push((sets, order));
            at = line.maker(&i.op.operands[0].value);
        }
        chain.reverse();
        Stages(chain)
    }

    /// The devices that take part, each once for every stage.
    pub(super) fn devices(&self) -> impl Iterator<Item = usize> {
        self.0.iter().flat_map(|(sets, _)| *sets).flatten().copied()
    }

    /// How many times every device has each share after these stages. `start` is the share of each device.
    pub(super) fn shares(&self, start: impl Iterator<Item = (usize, usize)>) -> HashMap<usize, BTreeMap<usize, u64>> {
        let mut have: HashMap<_, _> = start.map(|(d, share)| (d, BTreeMap::from([(share, 1u64)]))).collect();
        for (sets, _) in &self.0 {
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

    /// AR5 · L9: the devices make copies of one sum. They have the same bits only if all devices add in the same order. `share` is the
    /// share of each device before the first stage, and every device must have each share once after the last one.
    pub(super) fn same_sums(&self, x: &Type, share: &BTreeMap<usize, usize>, shares: &str, rule: Rule, t: &mut InferredResult) {
        if x.elem.is_whole_numbers() {
            return;
        }
        let mut sums = Sums::default();
        let mut have: BTreeMap<usize, usize> = share.iter().map(|(d, s)| (*d, sums.number(Step::Share(*s)))).collect();
        let mut before = have.clone();
        for (k, (sets, order)) in self.0.iter().enumerate() {
            before = have.clone();
            for (g, set) in sets.iter().enumerate() {
                let parts: Vec<usize> = set.iter().filter_map(|d| before.get(d).copied()).collect();
                let sum = match parts.len() {
                    0 | 1 => continue,
                    2 => sums.sum(&parts, &ReduceOrder::up(2)),
                    _ if order.list().is_none() => Some(sums.number(Step::Open(k, g))),
                    _ => sums.sum(&parts, order),
                };
                let Some(sum) = sum else { return };
                have.extend(set.iter().map(|d| (*d, sum)));
            }
        }
        let Some((a, first)) = have.first_key_value() else { return };
        let Some((b, other)) = have.iter().find(|(_, s)| *s != first) else { return };
        if self.0.iter().any(|(sets, order)| order.list().is_none() && sets.iter().any(|s| s.len() > 2)) {
            return t.open(Rule::AR6, format!("devices {a} and {b} do not get their copies from one group, and with `order=any` the copies can differ in the last digits"));
        }
        let mut why = format!("all devices must add in the same order, or their copies differ in the last digits, but device {b} adds in another order than device {a}");
        if share.values().collect::<HashSet<_>>().len() <= SHOWN {
            why += &format!(": `{}` on device {b}, and `{}` on device {a} (the numbers are {shares})", sums.show(*other), sums.show(*first));
        }
        let last = |d: &usize| self.0.last()?.0.iter().find(|s| s.contains(d));
        if let (Some(like), Some(set)) = (last(a), last(b)) {
            // the devices of the set in the order in which those of the other one have the same
            let to: Option<Vec<usize>> = like.iter().map(|d| set.iter().find(|e| before.get(e) == before.get(d)).copied()).collect();
            if let Some(to) = to.filter(|to| to.len() == set.len()) {
                let show = |s: &[usize]| s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
                why += &format!("; write `{{{}}}` instead of `{{{}}}`", show(&to), show(set));
            }
        }
        t.bad(rule, why);
    }
}
