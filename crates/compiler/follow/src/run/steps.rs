//! Exchanges of a run that do in other steps what the system does.
//!
//! ```text
//! the system   all_reduce y over the chips of a node, and then over the nodes      the run   all_reduce y over all ranks
//! ```
//!
//! What a tensor holds is followed from call to call, down to each part of a sum, so it is known already that both end with the same cells. Here
//! the steps are paired: those of one value on one rank, from what it gives first to what it has last. A sum that is not complete, a group that is
//! too small or a piece that is missing ends with something else, and stays `different`. So does a run without a value that the system reads
//! between its steps.

use moonlet::{Instr, ValueName};
use moonlet_same::Id;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::cells::number::is_whole;
use crate::compute::Proof;
use crate::piece::Piece;
use crate::piece::digit::Fixed;
use crate::run::Run;
use crate::run::end::NAMED;
use crate::system::{Moves, Program};

/// A call that was compared with the system.
pub(super) struct Met {
    /// The ranks, and the number of the call on each.
    pub(super) calls: Vec<(usize, usize)>,
    pub(super) places: Vec<String>,
    pub(super) moves: Moves,
    pub(super) given: Vec<Vec<Piece>>,
    /// For a sum, what all ranks have afterwards.
    pub(super) all: Vec<Piece>,
    /// The line that it was taken for.
    pub(super) taken: Option<usize>,
    /// What was said of it.
    pub(super) said: Option<(Proof, String)>,
}

/// These calls of a rank do what these lines do.
pub(super) struct Other {
    pub(super) rank: usize,
    pub(super) calls: Vec<usize>,
    pub(super) lines: Vec<usize>,
    /// The ranks that it meets in them.
    ranks: BTreeSet<usize>,
}

#[derive(Default)]
pub(super) struct Steps {
    pub(super) met: Vec<Met>,
    pub(super) other: Vec<Other>,
}

/// Which cells, and which terms of their sum.
type Has = (Fixed, Vec<Fixed>);

/// Steps of one rank, each of which goes on with what the one before made.
struct Chain {
    /// By their numbers in [`Steps::met`], and the place of the rank in each.
    steps: Vec<(usize, usize)>,
    first: Has,
    last: Has,
}

impl Met {
    /// What the rank at this place has of a value before and after it.
    fn around(&self, of: Id, at: usize) -> Option<(Has, Has)> {
        let find = |all: &[Piece]| all.iter().find(|p| p.of == of).map(|p| (p.fixed.clone(), p.sums.clone()));
        let before = find(&self.given[at])?;
        if self.moves == Moves::Reduce {
            return Some((before, find(&self.all)?));
        }
        let each = self.given.iter().map(|g| find(g)).collect::<Option<Vec<_>>>()?;
        Some((before, (gathered(&each)?, vec![])))
    }
}

/// Which cells several ranks have together, in any order. `None` if two have the same, if they are no piece, or if they are parts of a sum.
fn gathered(each: &[Has]) -> Option<Fixed> {
    if each.iter().any(|(_, sums)| !sums.is_empty()) {
        return None;
    }
    // cells are put together as the terms of a sum are
    let as_terms: Vec<Piece> = each.iter().map(|(fixed, _)| Piece { of: 0, dims: vec![], fixed: Fixed::new(), sums: vec![fixed.clone()] }).collect();
    let all = Piece::reduced(&as_terms.iter().collect::<Vec<_>>()).ok()?;
    Some(all.sums.into_iter().next().unwrap_or_default())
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
    fn chains_of_values(&self) -> HashMap<(Moves, Id), Vec<Vec<usize>>> {
        let later: HashSet<usize> = self.exchanges.iter().filter_map(|x| x.next).collect();
        let mut all = HashMap::new();
        for (k, x) in self.exchanges.iter().enumerate().filter(|(k, _)| !later.contains(k)) {
            let chain = std::iter::successors(Some(k), |k| self.exchanges[*k].next).collect();
            all.entry((x.moves, x.of)).or_insert_with(Vec::new).push(chain);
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
        let odd: BTreeSet<(Moves, Id)> = self.steps.met.iter().filter(|m| m.said.is_some()).flat_map(|m| m.given[0].iter().map(|g| (m.moves, g.of))).collect();
        // by the number of the call in `met`, the ranks for which it is right
        let mut right: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        if odd.is_empty() {
            return;
        }
        let (every, calls) = (p.chains_of_values(), self.steps.of_values());
        for (moves, of) in odd {
            let Some(lines) = every.get(&(moves, of)) else { continue };
            for r in 0..self.ranks.len() {
                let mut open: Vec<&Vec<usize>> = lines.iter().filter(|l| l.iter().any(|k| p.exchanges[*k].groups[r].len() > 1)).collect();
                let (same, other): (Vec<_>, Vec<_>) = self.steps.chains(&calls[&(moves, of)], of, r).into_iter().partition(|c| c.steps.iter().all(|(m, _)| self.steps.met[*m].said.is_none()));
                for chain in same {
                    let taken = |l: &&Vec<usize>| chain.steps.iter().any(|(m, _)| self.steps.met[*m].taken.is_some_and(|k| l.contains(&k)));
                    open.retain(|l| !taken(l));
                }
                for chain in other {
                    let Some(k) = open.iter().position(|l| p.ends_alike(l, r, &chain)) else { continue };
                    let lines = open.remove(k).clone();
                    let calls: Vec<usize> = chain.steps.iter().map(|(m, at)| self.steps.met[*m].calls[*at].1).collect();
                    let ranks = chain.steps.iter().flat_map(|(m, _)| self.steps.met[*m].calls.iter().map(|c| c.0)).collect();
                    chain.steps.iter().for_each(|(m, _)| _ = right.entry(*m).or_default().insert(r));
                    self.steps.other.push(Other { rank: r, calls, lines, ranks });
                }
            }
        }
        self.take_back(&right);
    }

    fn take_back(&mut self, right: &HashMap<usize, BTreeSet<usize>>) {
        let of = |m: &Met, k: usize| m.calls.iter().zip(&m.places).filter(|((r, _), _)| right.get(&k).is_some_and(|all| all.contains(r))).map(|((r, call), place)| (*r, *call, place.clone())).collect::<Vec<_>>();
        for (k, m) in self.steps.met.iter().enumerate() {
            for (r, call, place) in of(m, k) {
                if let Some(line) = m.taken {
                    self.ranks[r].done.remove(&line);
                    self.ranks[r].did.remove(&call);
                }
                let Some((proof, text)) = &m.said else { continue };
                self.found.iter_mut().filter(|(p, f)| p == proof && f.place == place && f.text == *text).for_each(|(_, f)| f.ranks.retain(|x| *x != r));
            }
        }
        self.found.retain(|(_, f)| !f.ranks.is_empty());
        for x in &self.steps.other {
            self.ranks[x.rank].done.extend(&x.lines);
        }
        // the same can have been said of another call in this place, and a line can have been taken by another one
        let mut again = vec![];
        for (k, m) in self.steps.met.iter().enumerate() {
            for ((r, _), place) in m.calls.iter().zip(&m.places).filter(|((r, _), _)| !right.get(&k).is_some_and(|all| all.contains(r))) {
                self.ranks[*r].done.extend(m.taken);
                again.extend(m.said.as_ref().filter(|_| !right.is_empty()).map(|(proof, text)| (*proof, *r, place.clone(), text.clone())));
            }
        }
        again.into_iter().for_each(|(proof, r, place, text)| self.say_of_value(proof, r, &place, text));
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
                let at = |k: usize| format!("the {} at {}", self.ranks[r].started[k].name(), self.ranks[r].started[k].call.place);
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
        for x in &self.steps.other {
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
            let named: Vec<String> = lines.iter().take(NAMED).map(|k| self.program.exchanges[*k].line.to_string()).collect();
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

impl Steps {
    /// The calls for each value, by their numbers in `met`.
    fn of_values(&self) -> HashMap<(Moves, Id), Vec<usize>> {
        let mut all: HashMap<_, Vec<usize>> = HashMap::new();
        for (k, m) in self.met.iter().enumerate() {
            let of: BTreeSet<Id> = m.given[0].iter().map(|g| g.of).collect();
            of.into_iter().for_each(|of| all.entry((m.moves, of)).or_default().push(k));
        }
        all
    }

    /// The calls of a rank that are in [`Steps::other`].
    pub(super) fn calls_of(&self, r: usize) -> HashSet<usize> {
        self.other.iter().filter(|x| x.rank == r).flat_map(|x| &x.calls).copied().collect()
    }

    /// What a rank did with a value in these calls, in its order.
    fn chains(&self, met: &[usize], of: Id, r: usize) -> Vec<Chain> {
        let mut own: Vec<(usize, usize, usize)> = met.iter().filter_map(|k| {
            let (k, m) = (*k, &self.met[*k]);
            let at = m.calls.iter().position(|c| c.0 == r)?;
            Some((m.calls[at].1, k, at))
        }).collect();
        own.sort_unstable();
        let mut all: Vec<Chain> = vec![];
        for (_, k, at) in own {
            let Some((before, after)) = self.met[k].around(of, at) else { continue };
            match all.iter_mut().find(|c| c.last == before) {
                Some(c) => {
                    c.steps.push((k, at));
                    c.last = after;
                }
                None => all.push(Chain { steps: vec![(k, at)], first: before, last: after }),
            }
        }
        all
    }
}

impl Program {
    /// Whether a rank has the same cells before and after these lines as before and after the calls. That a sum is complete is the end of both.
    fn ends_alike(&self, lines: &[usize], r: usize, run: &Chain) -> bool {
        let (first, last) = (&self.exchanges[lines[0]], &self.exchanges[lines[lines.len() - 1]]);
        let begins = run.first.0 == first.pieces[r] && self.is_part(first.of, &first.reads) != run.first.1.is_empty();
        let ends = run.last.0 == last.after[r] && self.is_part(last.of, &last.makes) != run.last.1.is_empty();
        begins && ends && lines.iter().all(|k| !self.exchanges[*k].padded)
    }
}

#[cfg(test)]
mod tests {
    use test_case::test_case;
    use crate::run::tests::told;

    /// `y = x @ w` over four ranks, whose pieces of `hidden` have the numbers of `split`.
    fn system(split: &str) -> String {
        format!("\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {{tok:4, hidden:8/{split}}} f32
  chip:ld2: load w ← ext → w : {{hidden:8/{split}, ffn:3}} f32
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
        format!("moonlet log 1\nrank {r} of 4\ninput x %0:float32[4,2]&0 at [0,{0}]\ninput w %1:float32[2,3]&1 at [{0},0]\naten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1\n{sums}", 2 * piece)
    }

    fn second(r: usize, sums: &str) -> String {
        format!("aten::mm(self=%2, mat2=%3) -> %5:float32[4,2]&5 @ f.py:3\naten::mm(self=%5, mat2=%4) -> %6:float32[4,5]&6 @ f.py:4\n{sums}result %6\nfinished\n")
            .replacen("aten", &format!("input v %3:float32[3,2]&3 at [0,{0}]\ninput u %4:float32[2,5]&4 at [{0},0]\naten", 2 * r), 1)
    }

    fn answer(system: &str, log: impl Fn(usize) -> String) -> String {
        told(system, &[0, 1, 2, 3].map(|r| (r.to_string(), log(r))))
    }

    const NOTE: &str = "matches the run adds over all 4 ranks in one step, the plan in two (nvswitch:ar1, ib:ar2). The last digits can differ";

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
    #[test_case(|_| String::new() => "different: rank 0 1 2 3: the result is z.p, before the ranks added up their parts; rank 0 1 2 3: never does nvswitch:ar3: all_reduce of z.p; rank 0 1 2 3: never does ib:ar4: all_reduce of z.c3"; "the second one left out")]
    fn two_sums(last: fn(usize) -> String) -> String {
        let said = answer(&twice(), |r| first(r, r, &sum("%2", 0, ALL, 2)) + &second(r, &last(r)));
        if said.starts_with("matches") { "matches".into() } else { said }
    }

    /// `x` is gathered over the chips and then over the nodes. `more`: lines after that.
    fn gathers(more: &str) -> String {
        format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level rack = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:8/(node·chip)}} f32\n  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → x.g1 : {{tok:8/node}} f32 ^chip  after(chip:ld1)\n  ib:ag2: all_gather x.g1 group=node axis=tok order=[0 1] → y : {{tok:8}} f32 ^  after(nvswitch:ag1)\n{more}")
    }

    fn gather(order: [usize; 4]) -> impl Fn(usize) -> String {
        let cat = order.map(|k| format!("%{}", k + 1)).join(", ");
        move |r| format!("moonlet log 1\nrank {r} of 4\ninput x %0:float32[2]&0 at [{}]\nbegin 0 c10d::allgather_(output_tensors=[[%1:float32[2]&1, %2:float32[2]&2, %3:float32[2]&3, %4:float32[2]&4]], input_tensors=[%0]) group {ALL} @ f.py:1\nwaited 0\naten::cat(tensors=[{cat}], dim=0) -> %5:float32[8]&5 @ f.py:2\nresult %5\nfinished\n", 2 * r)
    }

    #[test_case([0, 1, 2, 3] => "matchesthe run gathers over all 4 ranks in one step, the plan in two (nvswitch:ag1, ib:ag2)"; "in order")]
    #[test_case([0, 2, 1, 3] => "different: rank 0 1 2 3: the result is not y: the pieces of x are joined in the order [0, 2, 1, 3] (f.py:2)"; "in another order")]
    fn one_gather_over_all(order: [usize; 4]) -> String {
        answer(&gathers("  return y\n"), gather(order)).split("; ").next().unwrap().into()
    }

    /// The plan computes something of what it has between its steps, and the run does not have that.
    #[test]
    fn a_value_between_the_steps() {
        let said = answer(&gathers("  chip:e1: silu x.g1[tok/node] → z : {tok:8/node} f32 ^chip  after(nvswitch:ag1)\n  return y\n"), gather([0, 1, 2, 3]));
        assert!(said.starts_with("different: rank 0 1 2 3, f.py:1: nvswitch:ag1 is over the ranks [0, 1, 2, 3], and over [0, 1] in the plan"), "{said}");
    }

    /// The same with four chips in a node, and one step.
    fn flat() -> String {
        let system = system("chip").replace("  level node = chip × 2  nvswitch bw=900\n  level rack = node × 2  ib bw=50\n", "  level node = chip × 4  nvswitch bw=900\n").replace(" +node +chip", " +chip");
        let start = system.split_once("  nvswitch:ar1").unwrap().0;
        format!("{start}  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y : {{tok:4, ffn:3}} f32 ^  after(chip:m1)\n  return y\n")
    }

    #[test]
    fn more_steps_than_the_plan() {
        let said = answer(&flat(), |r| first(r, r, &(sum("%2", 0, nodes(r), 2) + &sum("%2", 1, chips(r), 2))) + "result %2\nfinished\n");
        assert!(said.starts_with("matches") && said.contains("the run adds over all 4 ranks in two steps, the plan in one (nvswitch:ar1). The last digits can differ"), "{said}");
    }

    /// The cells have the same places as those of the whole sum.
    #[test]
    fn a_part_of_the_sum_at_the_end() {
        let said = answer(&flat(), |r| first(r, r, &sum("%2", 0, chips(r), 2)) + "result %2\nfinished\n");
        assert!(said.starts_with("different") && said.contains("nvswitch:ar1 is over the ranks [0, 1], and over [0, 1, 2, 3] in the plan"), "{said}");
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
            first(r, r, "").replacen("aten", &(more + "aten"), 1) + &format!("aten::mm(self=%4, mat2=%5) -> %6:float32[4,3]&6 @ f.py:1\n{}waited 0\nwaited 1\nresult %2\nresult %6\nfinished\n", both.concat())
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
