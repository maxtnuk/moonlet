//! Exchanges of a run that do in other steps what the system does.
//!
//! ```text
//! the system   all_reduce y over the chips of a node, and then over the nodes      the run   all_reduce y over all ranks
//! the system   all_reduce y                                                        the run   reduce_scatter y, and all_gather of its pieces
//! ```
//!
//! What a tensor holds is followed from call to call, down to each part of a sum, so it is known already that both end with the same cells. Here
//! the steps are paired: those of one value on one rank, from what it gives first to what it has last. A sum that is not complete, a group that is
//! too small or a piece that is missing ends with something else, and stays `different`. So does a run without a value that the system reads
//! between its steps.

use moonlet::{Instr, ValueName, code};
use moonlet_same::Id;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::cells::number::is_whole;
use crate::compute::{self, Proof};
use crate::message::Message;
use crate::piece::Piece;
use crate::piece::digit::Fixed;
use crate::run::Run;
use crate::run::end::NAMED;
use crate::run::found::{Found, Kind};
use crate::run::instead::Instead;
use crate::run::spread::How;
use crate::system::{Exchange, Moves, Program};

/// A call that was compared with the system.
pub(super) struct Met {
    /// The ranks, and the number of the call on each.
    pub(super) calls: Vec<(usize, usize)>,
    pub(super) places: Vec<String>,
    pub(super) given: Vec<Vec<Piece>>,
    pub(super) does: Does,
    /// The line that it was taken for.
    pub(super) taken: Option<usize>,
    /// What was said of it.
    pub(super) said: Option<(Proof, Kind, Message)>,
}

pub(super) enum Does {
    /// What all ranks have afterwards.
    Reduce(Vec<Piece>),
    Gather,
    /// By rank: what it gives to each of the others, and what it gets.
    Scatter { parts: Vec<Vec<Vec<Piece>>>, got: Vec<Vec<Piece>> },
}

impl Does {
    fn name(&self) -> &'static str {
        match self {
            Does::Reduce(_) => Moves::Reduce.name(),
            Does::Gather => Moves::Gather.name(),
            Does::Scatter { .. } => How::Sum.name(),
        }
    }
}

/// These calls of a rank do what these lines do.
pub(super) struct Other {
    pub(super) rank: usize,
    pub(super) calls: Vec<usize>,
    pub(super) lines: Vec<usize>,
    /// The ranks that it meets in them.
    ranks: BTreeSet<usize>,
    /// What the calls are, each kind once, if there is a `reduce_scatter`.
    how: Option<String>,
}

#[derive(Default)]
pub(super) struct Steps {
    pub(super) met: Vec<Met>,
    pub(super) other: Vec<Other>,
}

/// Which cells, and which terms of their sum.
type Has = (Fixed, Vec<Fixed>);

/// A call of one rank for a value.
struct Step {
    /// Its number in [`Steps::met`], and the place of the rank there.
    met: usize,
    at: usize,
    before: Has,
    after: Has,
}

impl Met {
    /// What the rank at this place has of a value before and after it.
    fn around(&self, of: Id, at: usize) -> Option<(Has, Has)> {
        let find = |all: &[Piece]| all.iter().find(|p| p.of == of).map(|p| (p.fixed.clone(), p.sums.clone()));
        let together = |all: &[Vec<Piece>]| gathered(&all.iter().map(|g| find(g)).collect::<Option<Vec<_>>>()?);
        Some(match &self.does {
            Does::Reduce(all) => (find(&self.given[at])?, find(all)?),
            Does::Gather => (find(&self.given[at])?, together(&self.given)?),
            Does::Scatter { parts, got } => (together(&parts[at])?, find(&got[at])?),
        })
    }
}

/// Which cells these are together, in any order. `None` if two are the same, if they are no piece, or if they have different terms of a sum.
fn gathered(each: &[Has]) -> Option<Has> {
    let sums = &each.first()?.1;
    if each.iter().any(|(_, own)| own != sums) {
        return None;
    }
    // cells are put together as the terms of a sum are
    let as_terms: Vec<Piece> = each.iter().map(|(fixed, _)| Piece { of: 0, dims: vec![], fixed: Fixed::new(), sums: vec![fixed.clone()] }).collect();
    let all = Piece::reduced(&as_terms.iter().collect::<Vec<_>>()).ok()?;
    Some((all.sums.into_iter().next().unwrap_or_default(), sums.clone()))
}

impl Program {
    /// Finds for each exchange the one that alone goes on with its result.
    pub(crate) fn link_steps<'i>(&mut self, instrs: impl Iterator<Item = &'i Instr>) {
        let mut readers: HashMap<&ValueName, usize> = HashMap::new();
        for i in instrs {
            i.op.operands().iter().for_each(|o| *readers.entry(&o.value).or_default() += 1);
        }
        self.returns.iter().for_each(|(_, name, _)| *readers.entry(name).or_default() += 1);
        let mut reading: HashMap<&ValueName, usize> = HashMap::new();
        self.exchanges.iter().enumerate().for_each(|(k, x)| _ = reading.insert(&x.reads, k));
        let next: Vec<Option<usize>> = self.exchanges.iter().map(|x| {
            let k = *reading.get(&x.makes).filter(|_| readers.get(&x.makes) == Some(&1))?;
            let y = &self.exchanges[k];
            (y.moves == x.moves && y.of == x.of).then_some(k)
        }).collect();
        self.exchanges.iter_mut().zip(next).for_each(|(x, next)| x.next = next);
    }

    /// The lines, by their numbers, that only go on with an exchange in which this device takes part too.
    pub(crate) fn steps_after(&self, device: usize) -> HashSet<usize> {
        self.exchanges.iter().filter(|x| x.groups[device].len() > 1).filter_map(|x| x.next).collect()
    }

    /// The exchanges of each value, each with those that go on with its result.
    fn chains_of_values(&self) -> HashMap<Id, Vec<Vec<usize>>> {
        let later: HashSet<usize> = self.exchanges.iter().filter_map(|x| x.next).collect();
        let mut all = HashMap::new();
        for (k, x) in self.exchanges.iter().enumerate().filter(|(k, x)| matches!(x.moves, Moves::Reduce | Moves::Gather) && !later.contains(k)) {
            let chain = std::iter::successors(Some(k), |k| self.exchanges[*k].next).collect();
            all.entry(x.of).or_insert_with(Vec::new).push(chain);
        }
        all
    }

    fn is_part(&self, of: Id, name: &ValueName) -> bool {
        self.named(of).iter().any(|(n, ty)| n == name && ty.is_partial())
    }
}

impl Run<'_> {
    /// Takes back what was said of calls that end where the system ends, in other steps.
    pub(super) fn in_other_steps(&mut self) {
        let p = self.program;
        let odd: BTreeSet<Id> = self.steps.met.iter().filter(|m| m.said.is_some()).flat_map(|m| m.given[0].iter().map(|g| g.of)).collect();
        // by the number of the call in `met`, the ranks for which it is right
        let mut right: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        if odd.is_empty() {
            return;
        }
        let (every, calls, known) = (p.chains_of_values(), self.steps.of_values(), self.steps.other.len());
        for of in odd {
            let Some(lines) = every.get(&of) else { continue };
            for r in 0..self.ranks.len() {
                let lines = lines.iter().filter(|l| l.iter().any(|k| p.exchanges[*k].groups[r].len() > 1)).collect();
                for (steps, lines) in self.steps.paired(p, lines, self.steps.chains(&calls[&of], of, r), r) {
                    let met = || steps.iter().map(|s| &self.steps.met[s.met]);
                    let calls: Vec<usize> = steps.iter().map(|s| self.steps.met[s.met].calls[s.at].1).collect();
                    let ranks = met().flat_map(|m| m.calls.iter().map(|c| c.0)).collect();
                    let mut kinds: Vec<&str> = vec![];
                    met().map(|m| m.does.name()).for_each(|n| if !kinds.contains(&n) { kinds.push(n) });
                    let how = met().any(|m| matches!(m.does, Does::Scatter { .. })).then(|| listed(&kinds));
                    steps.iter().for_each(|s| _ = right.entry(s.met).or_default().insert(r));
                    self.steps.other.push(Other { rank: r, calls, lines, ranks, how });
                }
            }
        }
        self.take_back(&right);
        for x in self.steps.other.split_off(known) {
            if let Some(how) = &x.how {
                let own = self.in_place_of(&x, how.clone());
                self.instead.push(own);
            }
            self.steps.other.push(x);
        }
    }

    /// Where a rank exchanged some of this value in a way that is no step here, and how.
    fn exchanged_otherwise(&self, r: usize, of: Id) -> Option<String> {
        let rank = &self.ranks[r];
        rank.started.iter().enumerate().filter(|(k, s)| !s.single && !rank.did.contains_key(k)).map(|x| x.1).find(|s| {
            // such as a `gather` to one rank
            let unknown = s.moves.is_none() && s.spread.is_none() && s.scatter.is_none();
            let given = (unknown || s.message().is_some()) && s.given.as_ref().is_ok_and(|all| all.iter().any(|p| p.of == of));
            given || matches!(&s.step, Some(compute::Step::Placed(p)) if p.all.iter().any(|p| p.whole.of == of))
        }).map(|s| if s.message().is_some() { format!("message at {}", s.call.place) } else { format!("`{}` at {}", s.name(), s.call.place) })
    }

    /// A gather of other pieces is no evidence if the rank does the step before or after it in a way that is not compared:
    ///
    /// ```text
    /// the system   all_gather x over the chips of a node, and then over the nodes      the run   all_gather x over the nodes, and a broadcast of each chip
    /// ```
    pub(super) fn steps_in_other_ways(&mut self) {
        let ranks = |m: &Met| m.calls.iter().map(|c| c.0).collect::<BTreeSet<_>>();
        // a gather over other ranks than those of the line is a mistake in any order
        let step = |m: &Met| m.taken.is_some_and(|k| self.program.exchanges[k].groups[m.calls[0].0].iter().copied().collect::<BTreeSet<_>>() == ranks(m));
        let met = self.steps.met.iter().filter(|m| matches!(m.does, Does::Gather) && step(m));
        let open: Vec<(usize, String, Proof, Kind, Message, String)> = met.filter_map(|m| Some((m, m.said.as_ref()?))).flat_map(|(m, (proof, kind, text))| {
            let otherwise = |r: usize| m.given[0].iter().find_map(|p| self.exchanged_otherwise(r, p.of));
            m.calls.iter().zip(&m.places).filter_map(move |((r, _), place)| Some((*r, place.clone(), *proof, kind.clone(), text.clone(), otherwise(*r)?)))
        }).collect();
        for (r, place, proof, kind, text, other) in open {
            let said = |f: &Found| f.proof == proof && f.finding.place == place && f.says(&text);
            // for this rank it can be taken back already
            if let Some(f) = self.found.iter_mut().find(|f| said(f) && f.finding.ranks.contains(&r)) {
                f.finding.ranks.retain(|x| *x != r);
                self.say_kind(kind, Proof::Open, r, &place, text.with(format!("{}. It can be a step in another order: the {other} exchanges the same value, and is not compared as a step", text.text)));
            }
        }
        self.found.retain(|f| !f.finding.ranks.is_empty());
    }

    /// The lines that together exchange a value between these ranks, each going on with the result of the one before, if none of them was done yet.
    /// `begins`: whether the first one fits.
    pub(super) fn lines_over(&self, calls: &[(usize, usize)], begins: impl Fn(&Exchange) -> bool) -> Option<Vec<usize>> {
        let all = &self.program.exchanges;
        let ranks: BTreeSet<usize> = calls.iter().map(|c| c.0).collect();
        let open = |k: &usize| !all[*k].padded && ranks.iter().all(|r| !self.ranks[*r].done.contains(k));
        // all that a rank gets something from, through the ranks it meets
        let reached = |lines: &[usize], r: usize| lines.iter().fold(BTreeSet::from([r]), |met, k| met.iter().flat_map(|r| &all[*k].groups[*r]).chain(&met).copied().collect());
        (0..all.len()).filter(|k| begins(&all[*k])).find_map(|first| {
            let mut lines = vec![];
            for k in std::iter::successors(Some(first), |k| all[*k].next).take_while(open) {
                lines.push(k);
                if lines.len() > 1 && ranks.iter().all(|r| reached(&lines, *r) == ranks) {
                    return Some(lines);
                }
            }
            None
        })
    }

    /// One call for all of these lines, which is `how`.
    pub(super) fn did_in_one(&mut self, calls: &[(usize, usize)], lines: &[usize], how: &str) {
        let ranks: BTreeSet<usize> = calls.iter().map(|c| c.0).collect();
        for (r, call) in calls {
            let x = Other { rank: *r, calls: vec![*call], lines: lines.to_vec(), ranks: ranks.clone(), how: Some(how.into()) };
            let own = self.in_place_of(&x, how.into());
            self.instead.push(own);
            self.steps.other.push(x);
        }
    }

    /// A `reduce_scatter` whose piece the rank goes on with, so that no gather belongs to it.
    pub(super) fn only_scattered(&mut self) {
        let others: Vec<HashSet<usize>> = (0..self.ranks.len()).map(|r| self.steps.calls_of(r)).collect();
        let alone = self.steps.met.iter().filter(|m| matches!(m.does, Does::Scatter { .. }) && m.said.is_none()).flat_map(|m| {
            let calls: Vec<(usize, usize)> = m.calls.iter().filter(|(r, k)| !others[*r].contains(k)).copied().collect();
            m.taken.map_or_else(Vec::new, |line| self.instead(&calls, line, "`reduce_scatter`", |n| [n, n / m.calls.len()]))
        }).collect::<Vec<_>>();
        self.instead.extend(alone);
    }

    /// What a rank gives and gets in these calls, and in the lines.
    fn in_place_of(&self, x: &Other, how: String) -> Instead {
        let bytes = |k: &usize| {
            let s = &self.ranks[x.rank].started[*k];
            let (gives, n) = (s.bytes()?, s.group.ranks.len());
            Some([gives, if s.spread.is_some() { gives / n } else if s.moves == Some(Moves::Gather) { gives * n } else { gives }])
        };
        let own: Vec<usize> = x.lines.iter().copied().filter(|k| self.program.exchanges[*k].groups[x.rank].len() > 1).collect();
        let in_system: usize = own.iter().map(|k| self.program.exchanges[*k].bytes).sum();
        let in_run = x.calls.iter().try_fold([0; 2], |n, k| bytes(k).map(|b| [n[0] + b[0], n[1] + b[1]]));
        Instead { how: how.into(), rank: x.rank, in_run, in_system: [in_system; 2], exchanges: own }
    }

    fn take_back(&mut self, right: &HashMap<usize, BTreeSet<usize>>) {
        let of = |m: &Met, k: usize| m.calls.iter().zip(&m.places).filter(|((r, _), _)| right.get(&k).is_some_and(|all| all.contains(r))).map(|((r, call), place)| (*r, *call, place.clone())).collect::<Vec<_>>();
        for (k, m) in self.steps.met.iter().enumerate() {
            for (r, call, place) in of(m, k) {
                if let Some(line) = m.taken {
                    self.ranks[r].done.remove(&line);
                    self.ranks[r].did.remove(&call);
                }
                let Some((proof, _, text)) = &m.said else { continue };
                self.found.iter_mut().filter(|f| f.proof == *proof && f.finding.place == place && f.says(text)).for_each(|f| f.finding.ranks.retain(|x| *x != r));
            }
        }
        self.found.retain(|f| !f.finding.ranks.is_empty());
        for x in &self.steps.other {
            self.ranks[x.rank].done.extend(&x.lines);
        }
        // the same can have been said of another call in this place, and a line can have been taken by another one
        let mut again = vec![];
        for (k, m) in self.steps.met.iter().enumerate() {
            for ((r, _), place) in m.calls.iter().zip(&m.places).filter(|((r, _), _)| !right.get(&k).is_some_and(|all| all.contains(r))) {
                self.ranks[*r].done.extend(m.taken);
                again.extend(m.said.as_ref().filter(|_| !right.is_empty()).map(|(proof, kind, text)| (*proof, kind.clone(), *r, place.clone(), text.clone())));
            }
        }
        again.into_iter().for_each(|(proof, kind, r, place, text)| self.say_kind(kind, proof, r, &place, text));
    }

    /// Whether two ranks begin such a call and another one in different orders.
    pub(super) fn orders_of_other_steps(&mut self) {
        if self.steps.other.is_empty() {
            return;
        }
        let others: Vec<HashSet<usize>> = (0..self.ranks.len()).map(|r| self.steps.calls_of(r)).collect();
        let mut both: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for met in self.came.values() {
            for (r, x) in met {
                met.iter().filter(|(o, _)| o > r).for_each(|(o, y)| both.entry((*r, *o)).or_default().push((*x, *y)));
            }
        }
        let mut found = vec![];
        for ((first, r), mut calls) in both {
            calls.sort_unstable();
            // with the calls in the order of one rank, the other one had begun this one before if a later number came earlier
            let mut last = (0, 0);
            let mut turned = vec![];
            for c in &calls {
                if c.1 < last.1 {
                    turned.push((last, *c));
                }
                last = std::cmp::max_by_key(last, *c, |c| c.1);
            }
            let mut least = (usize::MAX, usize::MAX);
            for c in calls.iter().rev() {
                if c.1 > least.1 {
                    turned.push((*c, least));
                }
                least = std::cmp::min_by_key(least, *c, |c| c.1);
            }
            turned.sort_unstable();
            turned.dedup();
            for (x, y) in turned.into_iter().filter(|(x, y)| others[first].contains(&x.0) || others[first].contains(&y.0)) {
                let at = |k: usize| format!("the `{}` at {}", self.ranks[r].started[k].name(), self.ranks[r].started[k].call.place);
                found.push((r, format!("begins {} before {}, and rank {first} begins them in the other order. Libraries such as NCCL can wait for ever then", at(y.1), at(x.1))));
            }
        }
        found.into_iter().for_each(|(r, text)| self.say(true, r, "", text));
    }

    /// All ranks whose cells or terms these calls bring together: of 4 ranks in groups of 2, each meets only 2 others.
    /// `same`: what the ranks do for these lines.
    fn reached(x: &Other, same: &[&Other]) -> usize {
        let mut all = x.ranks.clone();
        loop {
            let more: BTreeSet<usize> = same.iter().filter(|y| all.contains(&y.rank)).flat_map(|y| &y.ranks).chain(&all).copied().collect();
            if more.len() == all.len() {
                return all.len();
            }
            all = more;
        }
    }

    /// One line for each kind, since a model has as many of them as layers.
    pub(super) fn other_steps(&self) -> Vec<String> {
        let mut kinds: BTreeMap<(Moves, usize, usize, usize, bool), BTreeSet<usize>> = BTreeMap::new();
        let mut same: HashMap<&[usize], Vec<&Other>> = HashMap::new();
        self.steps.other.iter().for_each(|x| same.entry(&x.lines).or_default().push(x));
        for x in self.steps.other.iter().filter(|x| x.how.is_none()) {
            let own: Vec<usize> = x.lines.iter().copied().filter(|k| self.program.exchanges[*k].groups[x.rank].len() > 1).collect();
            // the same step, for whose line another call was taken first
            if (own.len(), x.calls.len()) == (1, 1) {
                continue;
            }
            let first = &self.program.exchanges[own[0]];
            let whole = is_whole(&self.program.whole.all()[first.of].elem);
            kinds.entry((first.moves, Self::reached(x, &same[&x.lines[..]]), x.calls.len(), own.len(), whole)).or_default().extend(own);
        }
        kinds.into_iter().map(|((moves, n, run, plan, whole), lines)| {
            let named: Vec<String> = lines.iter().take(NAMED).map(|k| code(&self.program.exchanges[*k].line)).collect();
            let more = if lines.len() > NAMED { format!(" and {} more", lines.len() - NAMED) } else { String::new() };
            let does = if moves == Moves::Reduce { "adds" } else { "gathers" };
            let all = if n == self.ranks.len() { "all " } else { "" };
            let steps = |n: usize| ["one", "two", "three"].get(n - 1).map_or(n.to_string(), |w| w.to_string());
            let others = if run == plan { " others" } else { "" };
            let digits = if moves == Moves::Reduce && !whole { ". The last digits can differ" } else { "" };
            format!("the run {does} over {all}{n} ranks in {} step{}, the plan in {}{others} ({}{more}){digits}", steps(run), if run == 1 { "" } else { "s" }, steps(plan), named.join(", "))
        }).collect()
    }
}

/// `` `reduce_scatter`, an `all_reduce` and an `all_gather` ``
fn listed(kinds: &[&str]) -> String {
    let (first, more) = kinds.split_first().expect("one of them");
    let more: Vec<String> = more.iter().map(|n| format!("{} `{n}`", if n.starts_with('a') { "an" } else { "a" })).collect();
    match &more[..] {
        [] => code(first),
        [between @ .., last] => format!("{} and {last}", std::iter::once(code(first)).chain(between.iter().cloned()).collect::<Vec<_>>().join(", ")),
    }
}

impl Steps {
    /// The calls for each value, by their numbers in `met`.
    fn of_values(&self) -> HashMap<Id, Vec<usize>> {
        let mut all: HashMap<_, Vec<usize>> = HashMap::new();
        for (k, m) in self.met.iter().enumerate() {
            let of: BTreeSet<Id> = m.given[0].iter().map(|g| g.of).collect();
            of.into_iter().for_each(|of| all.entry(of).or_default().push(k));
        }
        all
    }

    /// The calls of a rank that are in [`Steps::other`].
    pub(super) fn calls_of(&self, r: usize) -> HashSet<usize> {
        self.other.iter().filter(|x| x.rank == r).flat_map(|x| &x.calls).copied().collect()
    }

    /// What a rank did with a value in these calls, in its order.
    fn chains(&self, met: &[usize], of: Id, r: usize) -> Vec<Vec<Step>> {
        let mut own: Vec<(usize, usize, usize)> = met.iter().filter_map(|k| {
            let at = self.met[*k].calls.iter().position(|c| c.0 == r)?;
            Some((self.met[*k].calls[at].1, *k, at))
        }).collect();
        own.sort_unstable();
        let mut all: Vec<Vec<Step>> = vec![];
        for (_, met, at) in own {
            let Some((before, after)) = self.met[met].around(of, at) else { continue };
            let step = Step { met, at, before, after };
            match all.iter_mut().find(|c| c[c.len() - 1].after == step.before) {
                Some(c) => c.push(step),
                None => all.push(vec![step]),
            }
        }
        all
    }

    /// The steps that do what some of these lines do, and are not said to be right already.
    fn paired(&self, p: &Program, mut open: Vec<&Vec<usize>>, chains: Vec<Vec<Step>>, r: usize) -> Vec<(Vec<Step>, Vec<usize>)> {
        let fine = |s: &Step| self.met[s.met].said.is_none();
        let takes = |s: &Step, l: &[usize]| self.met[s.met].taken.is_some_and(|k| l.contains(&k));
        let (same, other): (Vec<_>, Vec<_>) = chains.into_iter().partition(|c| c.iter().all(fine));
        open.retain(|l| !same.iter().flatten().any(|s| takes(s, l)));
        let mut pairs = vec![];
        for mut chain in other {
            while !chain.is_empty() {
                let found = (1..=chain.len()).find_map(|n| Some((n, open.iter().position(|l| self.ends_alike(p, l, r, &chain[..n]))?)));
                let (n, lines) = match found {
                    Some((n, k)) => (n, open.remove(k).clone()),
                    None => {
                        let Some((n, line)) = self.one_line(&chain) else {
                            chain.remove(0);
                            continue;
                        };
                        open.retain(|l| !l.contains(&line));
                        (n, vec![line])
                    }
                };
                let steps: Vec<Step> = chain.drain(..n).collect();
                if !steps.iter().all(|s| fine(s) && takes(s, &lines)) {
                    pairs.push((steps, lines));
                }
            }
        }
        pairs
    }

    /// A `reduce_scatter` for one line, and the gathers that give the rank all cells again: how many steps, and the line. The other lines of the
    /// sum can be done in ways that are no steps here, such as a gather of the parts.
    fn one_line(&self, chain: &[Step]) -> Option<(usize, usize)> {
        let first = &self.met[chain[0].met];
        let line = first.taken.filter(|_| matches!(first.does, Does::Scatter { .. }))?;
        let gathers = chain[1..].iter().take_while(|s| matches!(self.met[s.met].does, Does::Gather)).count();
        (2..=gathers + 1).find(|n| chain[n - 1].after.0 == chain[0].before.0).map(|n| (n, line))
    }

    /// Whether a rank has the same cells before and after these lines as before and after the calls. That a sum is complete is the end of both.
    fn ends_alike(&self, p: &Program, lines: &[usize], r: usize, run: &[Step]) -> bool {
        let (first, last) = (&p.exchanges[lines[0]], &p.exchanges[lines[lines.len() - 1]]);
        let (before, after) = (&run[0].before, &run[run.len() - 1].after);
        let begins = before.0 == first.pieces[r] && p.is_part(first.of, &first.reads) != before.1.is_empty();
        let ends = after.0 == last.after[r] && p.is_part(last.of, &last.makes) != after.1.is_empty();
        // a sum of two terms begins like one of four
        let terms = |s: &Step| if let Does::Gather = self.met[s.met].does { 1 } else { self.met[s.met].calls.len() };
        let alike = first.moves == Moves::Gather || lines.iter().map(|k| p.exchanges[*k].groups[r].len().max(1)).product::<usize>() == run.iter().map(terms).product::<usize>();
        begins && ends && alike && lines.iter().all(|k| !p.exchanges[*k].padded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::piece::digit::Digit;
    use crate::run::tests::told;
    use crate::{Answer, follow};
    use test_case::test_case;

    /// `y = x @ w` over four ranks, whose pieces of `hidden` have the numbers of `split`.
    fn system(split: &str) -> String {
        let same = if split == "chip" { " ^node" } else { "" };
        format!("\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {{tok:4, hidden:8/{split}}} f32{same}
  chip:ld2: load w ← ext → w : {{hidden:8/{split}, ffn:3}} f32{same}
  chip:m1: matmul x[tok, hidden/{split}], w[hidden/{split}, ffn] contract=hidden → y.p : {{tok:4, ffn:3}} f32 +node +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y.c1 : {{tok:4, ffn:3}} f32 +node ^chip  after(chip:m1)
  ib:ar2: all_reduce y.c1 group=node op=sum order=[0 1] → y : {{tok:4, ffn:3}} f32 ^  after(nvswitch:ar1)
  return y
")
    }

    /// The same, and then `z = y @ v`, which is added up over the two levels too.
    fn twice() -> String {
        system("(node·chip)").replace("  return y\n", "  chip:ld3: load v ← ext → v : {ffn:3, out:8/(node·chip)} f32
  chip:ld4: load u ← ext → u : {out:8/(node·chip), end:5} f32
  chip:m2: matmul y[tok, ffn], v[ffn, out/(node·chip)] contract=ffn → a : {tok:4, out:8/(node·chip)} f32  after(ib:ar2, chip:ld3)
  chip:m3: matmul a[tok, out/(node·chip)], u[out/(node·chip), end] contract=out → z.p : {tok:4, end:5} f32 +node +chip  after(chip:m2, chip:ld4)
  nvswitch:ar3: all_reduce z.p group=chip op=sum order=[0 1] → z.c3 : {tok:4, end:5} f32 +node ^chip  after(chip:m3)
  ib:ar4: all_reduce z.c3 group=node op=sum order=[0 1] → z : {tok:4, end:5} f32 ^  after(nvswitch:ar3)
  return z
")
    }

    fn sum(t: &str, number: usize, group: &str, line: usize) -> String {
        format!("begin {number} c10d::allreduce_(tensors=[!{t}]) group {group} reduce sum @ f.py:{line}\nwaited {number}\n")
    }

    const ALL: &str = "0 [0,1,2,3]";

    fn chips(r: usize) -> &'static str { ["1 [0,1]", "2 [2,3]"][r / 2] }
    fn nodes(r: usize) -> &'static str { ["3 [0,2]", "4 [1,3]"][r % 2] }

    fn first(r: usize, piece: usize, sums: &str) -> String {
        format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[4,2]&0 at [0,{0}]
input w %1:float32[2,3]&1 at [{0},0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1
{sums}"#, 2 * piece)
    }

    fn second(r: usize, sums: &str) -> String {
        format!(r#"aten::mm(self=%2, mat2=%3) -> %5:float32[4,2]&5 @ f.py:3
aten::mm(self=%5, mat2=%4) -> %6:float32[4,5]&6 @ f.py:4
{sums}result %6
finished
"#)
            .replacen("aten", &format!("input v %3:float32[3,2]&3 at [0,{0}]\ninput u %4:float32[2,5]&4 at [{0},0]\naten", 2 * r), 1)
    }

    fn answer(system: &str, log: impl Fn(usize) -> String) -> String {
        told(system, &[0, 1, 2, 3].map(|r| (r.to_string(), log(r))))
    }

    const NOTE: &str = "matches the run adds over all 4 ranks in one step, the plan in two (`nvswitch:ar1`, `ib:ar2`). The last digits can differ";

    /// With `chip·node`, rank 1 has the piece 2.
    #[test_case("(node·chip)", [0, 1, 2, 3]; "the outer level counts most")]
    #[test_case("(chip·node)", [0, 2, 1, 3]; "the inner level counts most")]
    fn one_sum_over_all(split: &str, pieces: [usize; 4]) {
        let said = answer(&system(split), |r| first(r, pieces[r], &sum("%2", 0, ALL, 2)) + "result %2\nfinished\n");
        assert_eq!(said.replacen("matches", "matches ", 1), NOTE);
    }

    #[test]
    fn whole_numbers_have_no_last_digits() {
        let said = answer(&system("(node·chip)").replace("f32", "i32"), |r| (first(r, r, &sum("%2", 0, ALL, 2)) + "result %2\nfinished\n").replace("float32", "int32"));
        assert!(said.starts_with("matches") && !said.contains("digits"), "{said}");
    }

    /// The groups of the run, in its order.
    #[test_case(&[chips, nodes] => "matches".to_string(); "as in the plan")]
    #[test_case(&[chips] => "different".to_string(); "the nodes left out")]
    #[test_case(&[nodes] => "different".to_string(); "the chips left out")]
    #[test_case(&[chips, chips] => "different".to_string(); "the chips twice")]
    #[test_case(&[|_| ALL, nodes] => "different".to_string(); "all, and the nodes again")]
    #[test_case(&[chips, |_| ALL] => "different".to_string(); "the chips, and all again")]
    fn sums_over(groups: &[fn(usize) -> &'static str]) -> String {
        let sums = |r: usize| groups.iter().enumerate().map(|(k, g)| sum("%2", k, g(r), 2)).collect::<String>();
        answer(&system("(node·chip)"), |r| first(r, r, &sums(r)) + "result %2\nfinished\n").split(':').next().unwrap().into()
    }

    #[test_case(|_| sum("%6", 1, ALL, 5) => "matches"; "both in one step")]
    #[test_case(|r| sum("%6", 1, chips(r), 5) + &sum("%6", 2, nodes(r), 5) => "matches"; "the second one in two")]
    #[test_case(|_| String::new() => "different: rank 0 1 2 3, f.py:4: the result is `z.p`, before the ranks added up their parts; rank 0 1 2 3: never does `nvswitch:ar3`: `all_reduce` of `z.p`; rank 0 1 2 3: never does `ib:ar4`: `all_reduce` of `z.c3`"; "the second one left out")]
    fn two_sums(last: fn(usize) -> String) -> String {
        let said = answer(&twice(), |r| first(r, r, &sum("%2", 0, ALL, 2)) + &second(r, &last(r)));
        if said.starts_with("matches") { "matches".into() } else { said }
    }

    /// `x` is gathered over the chips and then over the nodes. `more`: lines after that.
    fn gathers(more: &str) -> String {
        format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {{tok:8/(node·chip)}} f32
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → x.g1 : {{tok:8/node}} f32 ^chip  after(chip:ld1)
  ib:ag2: all_gather x.g1 group=node axis=tok order=[0 1] → y : {{tok:8}} f32 ^  after(nvswitch:ag1)
{more}"#)
    }

    fn gather(order: [usize; 4]) -> impl Fn(usize) -> String {
        let cat = order.map(|k| format!("%{}", k + 1)).join(", ");
        move |r| format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2]&0 at [{}]
begin 0 c10d::allgather_(output_tensors=[[%1:float32[2]&1, %2:float32[2]&2, %3:float32[2]&3, %4:float32[2]&4]], input_tensors=[%0]) group {ALL} @ f.py:1
waited 0
aten::cat(tensors=[{cat}], dim=0) -> %5:float32[8]&5 @ f.py:2
result %5
finished
"#, 2 * r)
    }

    #[test_case([0, 1, 2, 3] => "matchesthe run gathers over all 4 ranks in one step, the plan in two (`nvswitch:ag1`, `ib:ag2`)"; "in order")]
    #[test_case([0, 2, 1, 3] => "different: rank 0 1 2 3, f.py:2: the pieces of `x` are joined in the order [0, 2, 1, 3]. The result `y` comes from this"; "in another order")]
    fn one_gather_over_all(order: [usize; 4]) -> String {
        answer(&gathers("  return y\n"), gather(order)).split("; ").next().unwrap().into()
    }

    /// The plan gathers over the chips of a node, and then over the nodes. The run begins with the nodes, and then each chip gives the other one what
    /// it has. `turned`: the four pieces are joined in another order.
    #[test_case("broadcast", false => "unclear"; "a broadcast from each chip")]
    #[test_case("broadcast", true => "different"; "broadcasts, and another order")]
    #[test_case("messages", false => "unclear"; "messages")]
    #[test_case("messages", true => "different"; "messages, and another order")]
    #[test_case("zeros", false => "looks equal"; "pieces among zeros")]
    #[test_case("zeros", true => "different"; "pieces among zeros, and another order")]
    #[test_case("gather", false => "unclear"; "a gather to one rank")]
    #[test_case("nothing", false => "different"; "no second step")]
    fn half_of_the_steps_in_another_way(how: &str, turned: bool) -> &'static str {
        let said = answer(&gathers("  return y\n"), |r| {
            let (chip, group) = (r % 2, chips(r));
            let begin = |k: usize, call: String| format!("begin {k} c10d::{call} group {group} @ f.py:3\nwaited {k}\n");
            let (own, other) = ("%3:float32[4]&3", "%4:float32[4]&4");
            let both = if chip == 0 { [own, other] } else { [other, own] };
            let apart = |from: [&str; 2]| (0..2).map(|k| format!("aten::split(self={}, split_size=2, dim=0) -> [%{}:float32[2]&{m}, %{}:float32[2]&{m}] @ f.py:4\n", from[k], 10 + 2 * k, 11 + 2 * k, m = from[k].rsplit('&').next().unwrap())).collect::<String>();
            let second = match how {
                "broadcast" => (0..2).map(|k| begin(k + 1, format!("broadcast_(tensors=[{}], root_rank={k}, root_tensor=0, config=none)", both[k]))).collect::<String>() + &apart(both),
                "messages" => begin(1, format!("send(tensors=[{own}], dst={}, tag=0)", 1 - chip)) + &begin(2, format!("recv_(tensors=[{other}], src={}, tag=0)", 1 - chip)) + &apart(both),
                "zeros" => format!("aten::zeros(size=[8]) -> %5:float32[8]&5 @ f.py:3\naten::slice(self=%5, dim=0, start={}, end={}, step=1) -> %6:float32[4]&5 @ f.py:3\naten::copy_(self=!%6, src=%3) -> %6 @ f.py:3\n", 4 * chip, 4 * chip + 4)
                    + &begin(1, "allreduce_(tensors=[%5])".into()).replace(" @", " reduce sum @") + &apart(["%5:float32[8]&5"; 2]).lines().next().unwrap().replace("%11:float32[2]&5", "%11:float32[2]&5, %12:float32[2]&5, %13:float32[2]&5") + "\n",
                "gather" => begin(1, format!("gather_(output_tensors=[{}], input_tensors=[{own}], root_rank=0)", if chip == 0 { "[%7:float32[4]&7, %8:float32[4]&8]" } else { "" })) + &begin(2, format!("broadcast_(tensors=[{other}], root_rank=0, root_tensor=0, config=none)")) + &apart(both),
                _ => apart([own, own]),
            };
            let order = if turned { "%10, %11, %12, %13" } else { "%10, %12, %11, %13" };
            format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2]&0 at [{}]
begin 0 c10d::allgather_(output_tensors=[[%1:float32[2]&1, %2:float32[2]&2]], input_tensors=[%0]) group {} @ f.py:1
waited 0
aten::cat(tensors=[%1, %2], dim=0) -> {own} @ f.py:2
{second}aten::cat(tensors=[{order}], dim=0) -> %20:float32[8]&20 @ f.py:5
result %20
finished
"#, 2 * r, nodes(r))
        });
        let step = match how { "zeros" => "`all_reduce`", "messages" => "message", "gather" => "`gather_`", _ => "`broadcast`" };
        assert!(how == "nothing" || said.contains(&format!("than in the plan. It can be a step in another order: the {step} at f.py:3 ")), "{said}");
        ["matches", "different", "looks equal", "unclear"].into_iter().find(|k| said.starts_with(k)).expect("an answer")
    }

    /// Only the ranks that sent some of the same value in another way can have done the other step with it.
    #[test_case("%0:float32[2]&0", 2 => vec![2, 3]; "one node does")]
    #[test_case("%7:float32[4]&7", 4 => vec![0, 1, 2, 3]; "another value")]
    fn a_broadcast_that_is_no_step(sent: &str, ranks: usize) -> Vec<usize> {
        let system = gathers("  chip:ld2: load z ← ext → z : {k:4} f32 ^\n  return y\n");
        let log = |r: usize| {
            let sends = if r < ranks { format!("begin 1 c10d::broadcast_(tensors=[{sent}], root_rank=0, root_tensor=0, config=none) group {} @ f.py:2\nwaited 1\n", chips(r)) } else { String::new() };
            format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2]&0 at [{}]
input z %7:float32[4]&7 at [0]
begin 0 c10d::allgather_(output_tensors=[[%1:float32[2]&1, %2:float32[2]&2]], input_tensors=[%0]) group {} @ f.py:1
waited 0
{sends}aten::cat(tensors=[%1, %2, %1, %2], dim=0) -> %3:float32[8]&3 @ f.py:3
result %3
finished
"#, 2 * r, nodes(r))
        };
        let logs = [0, 1, 2, 3].map(|r| (r.to_string(), log(r)));
        let Ok(Answer::Different(all)) = follow(&moonlet::System::parse("f", &system).unwrap(), &logs, &moonlet::ops::known()) else { panic!("the result is wrong") };
        all.into_iter().find(|f| f.sure && f.text.starts_with("`ib:ag2` gets another piece")).expect("it is evidence").ranks
    }

    /// The plan gathers `tok` over the chips of a node. The run gathers `h` over the nodes, and also sends `x` in a broadcast.
    #[test]
    fn a_gather_over_other_ranks_and_a_broadcast() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {h:4/node, tok:4/chip} f32
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {h:4/node, tok:4} f32 ^chip  after(chip:ld1)
  return y
"#;
        let said = answer(system, |r| {
            let over = nodes(r);
            let sent = if r < 2 { "%0" } else { "%9:float32[2,2]&9" };
            format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2,2]&0 at [{},{}]
begin 0 c10d::broadcast_(tensors=[{sent}], root_rank=0, root_tensor=0, config=none) group {over} @ f.py:1
waited 0
begin 1 c10d::allgather_(output_tensors=[[%1:float32[2,2]&1, %2:float32[2,2]&2]], input_tensors=[%0]) group {over} @ f.py:2
waited 1
aten::cat(tensors=[%1, %2], dim=0) -> %3:float32[4,2]&3 @ f.py:3
result %3
finished
"#, 2 * (r / 2), 2 * (r % 2))
        });
        assert!(said.starts_with("different: rank 0 2, f.py:2: `nvswitch:ag1` is over the ranks [0, 2], and over [0, 1] in the plan"), "{said}");
    }

    /// Steps such as `s:c`, one after the other from `%2` with `rows` rows. `s` is a `reduce_scatter`, `r` an `all_reduce`, `g` an `all_gather`,
    /// and `b` one whose pieces are joined backwards. Over the chips of a node, the nodes, or the whole world.
    fn steps(r: usize, steps: &str, mut rows: usize) -> String {
        let (mut last, mut text) = (2, String::new());
        for (k, step) in steps.split_whitespace().enumerate() {
            let (kind, over) = step.split_once(':').unwrap();
            let (group, n) = match over { "c" => (chips(r), 2), "n" => (nodes(r), 2), _ => (ALL, 4) };
            let t = |id: usize, rows: usize| format!("%{id}:float32[{rows},3]&{id}");
            let id = 10 * (k + 1);
            let (call, then) = match kind {
                "r" => {
                    text += &sum(&format!("%{last}"), k, group, 2);
                    continue;
                }
                "s" => {
                    rows /= n;
                    (format!("_reduce_scatter_base_(output_tensor={}, input_tensor=%{last}, config=none) group {group} reduce sum", t(id, rows)), String::new())
                }
                _ => {
                    let pieces: Vec<String> = (1..=n).map(|j| t(id + j, rows)).collect();
                    let mut order: Vec<String> = (1..=n).map(|j| format!("%{}", id + j)).collect();
                    if kind == "b" {
                        order.reverse();
                    }
                    let call = format!("allgather_(output_tensors=[[{}]], input_tensors=[%{last}]) group {group}", pieces.join(", "));
                    rows *= n;
                    (call, format!("aten::cat(tensors=[{}], dim=0) -> {} @ f.py:4\n", order.join(", "), t(id, rows)))
                }
            };
            text += &format!("begin {k} c10d::{call} @ f.py:3\nwaited {k}\n{then}");
            last = id;
        }
        format!("{text}result %{last}\nfinished\n")
    }

    /// The plan adds up over the chips of a node, and then over the nodes.
    #[test_case("s:c r:n g:c" => "matches"; "the nodes in between")]
    #[test_case("s:n r:c g:n" => "matches"; "the chips in between")]
    #[test_case("s:c g:c r:n" => "matches"; "the first step")]
    #[test_case("r:c s:n g:n" => "matches"; "the second step")]
    #[test_case("s:w g:w" => "matches"; "all at once")]
    #[test_case("s:c s:n g:n g:c" => "matches"; "each step with pieces of the one before")]
    #[test_case("s:c r:n" => "different"; "no gather")]
    #[test_case("s:c r:n b:c" => "different"; "the pieces in another order")]
    #[test_case("s:c g:c" => "different"; "without the nodes")]
    #[test_case("s:c r:n r:n g:c" => "different"; "the nodes twice")]
    #[test_case("s:c r:c g:c" => "different"; "the chips twice")]
    #[test_case("s:c r:n g:n" => "different"; "a gather over other ranks")]
    #[test_case("s:c r:n g:c r:n" => "different"; "the whole sum added again")]
    fn a_scattered_sum(run: &str) -> &'static str {
        let said = answer(&system("(node·chip)"), |r| first(r, r, "") + &steps(r, run, 4));
        ["matches", "different"].into_iter().find(|k| said.starts_with(k)).unwrap_or("something else")
    }

    #[test_case(&[(0, 0), (1, 0)] => Some((0, 0)); "all cells of one term")]
    #[test_case(&[(0, 0), (1, 1)] => None; "of two terms")]
    #[test_case(&[(0, 0), (0, 0)] => None; "the same cells")]
    fn cells_together(each: &[(usize, usize)]) -> Option<(usize, usize)> {
        let fixed = |axis, k| Fixed::from_iter([(Digit::new(axis, 1, 2), k)]);
        let has: Vec<Has> = each.iter().map(|(cells, term)| (fixed("tok", *cells), vec![fixed("hidden", *term)])).collect();
        gathered(&has).map(|(cells, terms)| (cells.len(), *terms[0].values().next().unwrap()))
    }

    /// The sum over two levels is done as in the plan, and only the gather over two others is not. 16 ranks.
    #[test]
    fn steps_that_are_as_in_the_plan_are_not_named() {
        let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50
  level row = rack × 2  ib bw=50
  level hall = row × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {tok:4/(row·rack), hidden:4/(node·chip)} f32
  chip:e1: sum x[tok/(row·rack), hidden/(node·chip)] over=hidden → y.p : {tok:4/(row·rack)} f32 +node +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y.c1 : {tok:4/(row·rack)} f32 +node ^chip  after(chip:e1)
  ib:ar2: all_reduce y.c1 group=node op=sum order=[0 1] → y.s : {tok:4/(row·rack)} f32 ^node ^chip  after(nvswitch:ar1)
  ib:ag3: all_gather y.s group=rack axis=tok order=[0 1] → y.g3 : {tok:4/row} f32 ^rack ^node ^chip  after(ib:ar2)
  ib:ag4: all_gather y.g3 group=row axis=tok order=[0 1] → y : {tok:4} f32 ^  after(ib:ag3)
  return y
";
        let log = |r: usize| {
            let (chip, piece) = (r % 4, r / 4);
            let pair = |a: usize, b: usize| format!("{} [{},{}]", 100 + 16 * a + b, a, b);
            let node = pair(r - r % 2, r - r % 2 + 1);
            let rack = pair(4 * piece + chip % 2, 4 * piece + chip % 2 + 2);
            let all = [0, 1, 2, 3].map(|k| (4 * k + chip).to_string()).join(",");
            format!(r#"moonlet recording 1
rank {r} of 16
input x %0:float32[1,1]&0 at [{piece},{chip}]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %2:float32[1]&2 @ f.py:1
{}{}begin 2 c10d::_allgather_base_(output_tensor=%3:float32[4]&3, input_tensor=%2) group {} [{all}] @ f.py:3
waited 2
result %3
finished
"#, sum("%2", 0, &node, 2), sum("%2", 1, &rack, 2), 900 + chip)
        };
        let said = told(system, &(0..16).map(|r| (r.to_string(), log(r))).collect::<Vec<_>>());
        assert_eq!(said, "matchesthe run gathers over 4 ranks in one step, the plan in two (`ib:ag3`, `ib:ag4`)");
    }

    /// One level is a gather of the parts and their sum, `%5`, and the other one a `reduce_scatter` with or without its gather.
    #[test_case(chips, "s:n g:n" => "matches"; "the chips first")]
    #[test_case(nodes, "s:c g:c" => "matches"; "the nodes first")]
    #[test_case(chips, "s:n" => "different"; "no gather at the end")]
    #[test_case(chips, "s:n b:n" => "different"; "the pieces in another order")]
    #[test_case(chips, "s:c g:c" => "different"; "the chips twice")]
    fn a_scattered_sum_after_a_gathered_one(over: fn(usize) -> &'static str, run: &str) -> &'static str {
        let said = answer(&system("(node·chip)"), |r| {
            let parts = format!("begin 9 c10d::allgather_(output_tensors=[[%3:float32[4,3]&3, %4:float32[4,3]&4]], input_tensors=[%2]) group {} @ f.py:2\nwaited 9\naten::add(self=%3, other=%4, alpha=1) -> %5:float32[4,3]&5 @ f.py:2\n", over(r));
            first(r, r, "") + &parts + &steps(r, run, 4).replace("input_tensor=%2,", "input_tensor=%5,")
        });
        ["matches", "different"].into_iter().find(|k| said.starts_with(k)).unwrap_or("something else")
    }

    /// All parts are gathered at once, and `sum` adds them up to `%9`.
    #[test_case("(node·chip)", "all", "" => "matches"; "all of them")]
    #[test_case("(chip·node)", "all", "" => "matches"; "with the inner level counting most")]
    #[test_case("(node·chip)", "three", "" => "different"; "one is left out")]
    #[test_case("(node·chip)", "twice", "" => "different"; "one is added twice")]
    #[test_case("(node·chip)", "all", "again" => "different"; "and the nodes again")]
    fn parts_of_all_steps_at_once(split: &str, sum: &str, more: &str) -> &'static str {
        let said = answer(&system(split), |r| {
            let order = match sum { "three" => vec![4, 5], "twice" => vec![4, 5, 5], _ => vec![4, 5, 6] };
            let mut last = "%3".to_string();
            let adds: String = order.iter().enumerate().map(|(k, t)| {
                let line = format!("aten::add(self={last}, other=%{t}, alpha=1) -> %{}:float32[4,3]&{} @ f.py:3\n", 20 + k, 20 + k);
                last = format!("%{}", 20 + k);
                line
            }).collect();
            let again = if more == "again" { super::tests::sum(&last, 8, nodes(r), 4) } else { String::new() };
            let piece = if split == "(chip·node)" { [0, 2, 1, 3][r] } else { r };
            first(r, piece, "") + &format!(r#"begin 7 c10d::allgather_(output_tensors=[[%3:float32[4,3]&3, %4:float32[4,3]&4, %5:float32[4,3]&5, %6:float32[4,3]&6]], input_tensors=[%2]) group {ALL} @ f.py:2
waited 7
{adds}{again}result {last}
finished
"#)
        });
        assert_eq!(sum == "three", said.contains("never does `nvswitch:ar1`") && said.contains("never does `ib:ar2`"), "{said}");
        if said.starts_with("matches") {
            assert_eq!(said, "matches`all_gather` and a sum for `nvswitch:ar1`, `ib:ar2`, which are each an `all_reduce` in the plan. A rank gives 48 bytes and gets 192, and in the plan it gives 96 and gets 96. The last digits can differ");
        }
        ["matches", "different"].into_iter().find(|k| said.starts_with(k)).unwrap_or("something else")
    }

    /// Two sums, of which each is done at once in another way: what is said of the first is said once.
    #[test]
    fn parts_of_all_steps_and_another_sum() {
        let said = answer(&twice(), |r| first(r, r, "") + &format!("begin 7 c10d::_allgather_base_(output_tensor=%8:float32[4,4,3]&8, input_tensor=%2) group {ALL} @ f.py:2\nwaited 7\naten::sum(self=%8, dim=[0], keepdim=false, dtype=none) -> %9:float32[4,3]&9 @ f.py:3\n") + &second(r, &sum("%6", 8, ALL, 5)).replace("self=%2,", "self=%9,"));
        assert!(said.starts_with("matches") && said.contains("A rank gives 48 bytes and gets 192, and in the plan it gives 96 and gets 96"), "{said}");
    }

    /// The plan computes something of the sum of a node, and the run never has that.
    #[test]
    fn parts_of_all_steps_and_a_value_between_them() {
        let system = system("(node·chip)").replace("  return y\n", "  chip:e1: scale y.c1[tok, ffn] by=2 → z : {tok:4, ffn:3} f32 +node ^chip  after(nvswitch:ar1)\n  return y\n");
        let said = answer(&system, |r| first(r, r, "") + &format!(r#"begin 7 c10d::_allgather_base_(output_tensor=%3:float32[4,4,3]&3, input_tensor=%2) group {ALL} @ f.py:2
waited 7
aten::sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %9:float32[4,3]&9 @ f.py:3
result %9
finished
"#));
        assert!(said.starts_with("different") && said.contains("f.py:2: `all_gather` of `y.p`, which the plan does not do"), "{said}");
    }

    /// Three levels: the lines that go on with each other, of which the ranks do the first ones, or all.
    #[test_case(&[0, 1, 2, 3], None => Some(vec![0, 1]); "the first two levels")]
    #[test_case(&[0, 1, 2, 3, 4, 5, 6, 7], None => Some(vec![0, 1, 2]); "all levels")]
    #[test_case(&[0, 1], None => None; "one level is no other way")]
    #[test_case(&[0, 1, 4, 5], None => None; "the first level and the last one")]
    #[test_case(&[0, 1, 2, 3], Some(1) => None; "a line that is done")]
    fn lines_that_are_done_at_once(ranks: &[usize], done: Option<usize>) -> Option<Vec<usize>> {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50
  level row = rack × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {h:8/(rack·node·chip)} f32
  chip:e1: sum x[h/(rack·node·chip)] over=h → y.p : {} f32 +rack +node +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y.c1 : {} f32 +rack +node ^chip  after(chip:e1)
  ib:ar2: all_reduce y.c1 group=node op=sum order=[0 1] → y.c2 : {} f32 +rack ^node ^chip  after(nvswitch:ar1)
  ib:ar3: all_reduce y.c2 group=rack op=sum order=[0 1] → y : {} f32 ^  after(ib:ar2)
  return y
"#;
        let program = Program::of(&moonlet::System::parse("f", system).unwrap(), &moonlet::ops::known()).unwrap();
        let logs = (0..8).map(|r| crate::log::Log::parse(&format!("{r}"), &format!("moonlet recording 1\nrank {r} of 8\nfinished\n")).unwrap()).collect();
        let calls: Vec<(usize, usize)> = ranks.iter().map(|r| (*r, 0)).collect();
        let mut run = Run::new(&program, logs);
        run.ranks[1].done.extend(done);
        run.lines_over(&calls, |x| x.reads.to_string() == "y.p")
    }

    /// `s` and `g` as in [`steps`], each of a value whose 4 pieces the ranks 0 to 3 have.
    #[test_case("s:0123 g:01 g:0123" => Some((3, 7)); "gathered in two steps")]
    #[test_case("s:0123 g:01" => None; "gathered by some only")]
    #[test_case("g:01" => None; "no sum")]
    fn a_sum_for_one_line(run: &str) -> Option<(usize, usize)> {
        let steps: Vec<(&str, usize)> = run.split_whitespace().map(|s| s.split_once(':').unwrap()).map(|(kind, ranks)| (kind, ranks.len())).collect();
        let has = |n: usize| (if n == 4 { Fixed::new() } else { Fixed::from_iter([(Digit::new("tok", 1, 4 / n), 0)]) }, vec![]);
        let does = |kind: &str| if kind == "s" { Does::Scatter { parts: vec![], got: vec![] } } else { Does::Gather };
        let met = steps.iter().map(|(kind, _)| Met { calls: vec![], places: vec![], given: vec![], does: does(kind), taken: (*kind == "s").then_some(7), said: None }).collect();
        let chain: Vec<Step> = steps.iter().enumerate().map(|(met, (kind, n))| if *kind == "s" { Step { met, at: 0, before: has(4), after: has(1) } } else { Step { met, at: 0, before: has(1), after: has(*n) } }).collect();
        Steps { met, other: vec![] }.one_line(&chain)
    }

    /// The sum is complete already, and then the parts are added up again.
    #[test_case("" => "matches"; "once")]
    #[test_case(ALL => "different"; "and again")]
    fn a_sum_that_is_done_twice(again: &str) -> &'static str {
        let said = answer(&system("(node·chip)"), |r| {
            let scattered = steps(r, "s:c g:c", 4);
            let scattered = scattered.strip_suffix("result %20\nfinished\n").unwrap();
            let parts = format!("begin 9 c10d::allgather_(output_tensors=[[%3:float32[4,3]&3, %4:float32[4,3]&4]], input_tensors=[%20]) group {} @ f.py:2\nwaited 9\naten::add(self=%3, other=%4, alpha=1) -> %5:float32[4,3]&5 @ f.py:2\n", nodes(r));
            let again = if again.is_empty() { String::new() } else { sum("%2", 10, again, 5) };
            first(r, r, "") + scattered + &parts + &again + "result %5\nfinished\n"
        });
        ["matches", "different"].into_iter().find(|k| said.starts_with(k)).unwrap_or("something else")
    }

    #[test]
    fn what_a_scattered_sum_sends() {
        let said = answer(&system("(node·chip)"), |r| first(r, r, "") + &steps(r, "s:c r:n g:c", 4));
        // 12 numbers, 6 and 6, of which it gets 6, 6 and 12
        assert_eq!(said, "matches`reduce_scatter`, an `all_reduce` and an `all_gather` for `nvswitch:ar1`, `ib:ar2`, which are each an `all_reduce` in the plan. A rank gives 96 bytes and gets 96, and in the plan it gives 96 and gets 96. The last digits can differ");
    }

    #[test]
    fn one_node_does_not_gather() {
        let said = answer(&system("(node·chip)"), |r| first(r, r, "") + &steps(r, if r < 2 { "s:c r:n g:c" } else { "s:c r:n" }, 4));
        assert!(said.starts_with("different"), "{said}");
    }

    #[test]
    fn a_scattered_sum_and_a_value_between_the_steps() {
        let system = system("(node·chip)").replace("  return y\n", "  chip:e1: scale y.c1[tok, ffn] by=2 → z : {tok:4, ffn:3} f32 +node ^chip  after(nvswitch:ar1)\n  return y\n");
        let said = answer(&system, |r| first(r, r, "") + &steps(r, "s:c r:n g:c", 4));
        assert!(said.starts_with("different") && said.contains("`ib:ar2` gets another piece of `y.c1` than in the plan"), "{said}");
    }

    /// The plan adds up over the chips, and gathers the rows over the nodes. The gather that ends the sum is not that one.
    #[test_case("s:c g:c g:n" => "matches".to_string(); "right")]
    #[test_case("r:c g:n" => "matches".to_string(); "as in the plan")]
    #[test_case("s:c g:c" => "different".to_string(); "the rows of one node")]
    #[test_case("s:c g:c b:n" => "different".to_string(); "the nodes in another order")]
    #[test_case("s:c g:c g:n r:c" => "different".to_string(); "and added again")]
    fn a_scattered_sum_before_a_gather(run: &str) -> String {
        let one = system("chip").replace("hidden:8", "hidden:4").replace("tok:4", "tok:8/node").replace("[tok,", "[tok/node,").replace(" +node +chip", " +chip").replace(" +node ^chip", " ^chip").replace("y.c1", "y.s").replace("{tok:8/node, hidden:4/chip} f32 ^node", "{tok:8/node, hidden:4/chip} f32")
            .replace("ib:ar2: all_reduce y.s group=node op=sum order=[0 1] → y : {tok:8/node, ffn:3}", "ib:ag2: all_gather y.s group=node axis=tok order=[0 1] → y : {tok:8, ffn:3}");
        let log = |r: usize| first(r, r % 2, "").replacen("at [0,", &format!("at [{},", 4 * (r / 2)), 1) + &steps(r, run, 4);
        let said = answer(&one, log);
        if said.starts_with("matches") { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    /// The plan computes something of what it has between its steps, and the run does not have that.
    #[test]
    fn a_value_between_the_steps() {
        let said = answer(&gathers("  chip:e1: silu x.g1[tok/node] → z : {tok:8/node} f32 ^chip  after(nvswitch:ag1)\n  return y\n"), gather([0, 1, 2, 3]));
        assert!(said.starts_with("different: rank 0 1 2 3, f.py:1: `nvswitch:ag1` is over the ranks [0, 1, 2, 3], and over [0, 1] in the plan"), "{said}");
    }

    /// The same with four chips in a node, and one step.
    fn flat() -> String {
        let system = system("chip").replace("  level node = chip × 2  nvswitch bw=900\n  level rack = node × 2  ib bw=50\n", "  level node = chip × 4  nvswitch bw=900\n").replace(" +node +chip", " +chip").replace(" ^node", "");
        let start = system.split_once("  nvswitch:ar1").unwrap().0;
        format!("{start}  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y : {{tok:4, ffn:3}} f32 ^  after(chip:m1)\n  return y\n")
    }

    #[test]
    fn more_steps_than_the_plan() {
        let said = answer(&flat(), |r| first(r, r, &(sum("%2", 0, nodes(r), 2) + &sum("%2", 1, chips(r), 2))) + "result %2\nfinished\n");
        assert!(said.starts_with("matches") && said.contains("the run adds over all 4 ranks in two steps, the plan in one (`nvswitch:ar1`). The last digits can differ"), "{said}");
    }

    /// The cells have the same places as those of the whole sum.
    #[test]
    fn a_part_of_the_sum_at_the_end() {
        let said = answer(&flat(), |r| first(r, r, &sum("%2", 0, chips(r), 2)) + "result %2\nfinished\n");
        assert!(said.starts_with("different") && said.contains("`nvswitch:ar1` is over the ranks [0, 1], and over [0, 1, 2, 3] in the plan"), "{said}");
    }

    /// Two sums that do not need each other: `y`, and `y` of other inputs. Rank 1 begins them the other way round.
    #[test_case([false; 4] => "matches"; "one order")]
    #[test_case([true; 4] => "matches"; "another order on all ranks")]
    #[test_case([false, true, false, false] => "different"; "two orders")]
    #[test_case([false, false, true, true] => "different"; "two orders, each on one node")]
    fn the_order_of_two_sums(turned: [bool; 4]) -> &'static str {
        let one = system("(node·chip)");
        let (head, lines) = one.split_once("program\n").unwrap();
        let lines = lines.replace("  return y\n", "");
        let other = lines.replace("ld1", "ld3").replace("ld2", "ld4").replace("chip:m1", "chip:m2").replace("ar1", "ar3").replace("ar2", "ar4").replace("load x", "load a").replace("→ x ", "→ a ").replace("matmul x", "matmul a").replace("load w", "load b").replace("→ w ", "→ b ").replace(" w[", " b[").replace("y.", "z.").replace("→ y ", "→ z ");
        let system = format!("{head}program\n{lines}{other}  return y, z\n");
        let said = answer(&system, |r| {
            let begin = |work: usize, t: &str, group: &str| format!("begin {work} c10d::allreduce_(tensors=[{t}]) group {group} reduce sum @ f.py:{work}\n");
            // the second one has a communicator of its own
            let mut both = [begin(0, "%2", ALL), begin(1, "%6", "9 [0,1,2,3]")];
            if turned[r] {
                both.reverse();
            }
            let more = format!("input a %4:float32[4,2]&4 at [0,{0}]\ninput b %5:float32[2,3]&5 at [{0},0]\n", 2 * r);
            first(r, r, "").replacen("aten", &(more + "aten"), 1) + &format!(r#"aten::mm(self=%4, mat2=%5) -> %6:float32[4,3]&6 @ f.py:1
{}waited 0
waited 1
result %2
result %6
finished
"#, both.concat())
        });
        if said.starts_with("matches") { "matches" } else if said.contains("in the other order. Libraries") { "different" } else { "something else" }
    }

    /// Nobody knows what is added up, but its number of cells is enough for the plan.
    #[test]
    fn a_sum_that_is_not_understood() {
        let said = answer(&system("(node·chip)"), |r| first(r, r, "").replace("aten::mm", "aten::foreign") + &sum("%2", 0, ALL, 2) + "result %2\nfinished\n");
        assert!(said.starts_with("unclear"), "{said}");
    }
}
