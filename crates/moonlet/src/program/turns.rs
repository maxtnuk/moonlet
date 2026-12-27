//! Rounds of a loop that overlap: which line of which round waits for which. **Provisional**, like loops (SPEC-PROVISIONAL 4).
//!
//! ```text
//! loop i:4 ahead=2:   m1  ar1  m2  ar2        m2 needs ar1, so a round has two stages: m1 ar1 | m2 ar2
//!
//! chip      m1₀ m1₁ m2₀ m1₂ m2₁ m1₃ m2₂ m2₃
//! nvswitch      ar1₀ ar1₁ ar2₀ ar1₂ ar2₁ …    ar1₀ is hidden behind m1₁
//! ```
//!
//! In every turn a new round begins, and the rounds before it go on by one stage. Everybody who follows a loop with `ahead` takes the order from here: the
//! executor, and the count of what is in the memories.

use crate::ops::Kind;
use crate::program::lines::Lines;
use crate::system::Placed;
use crate::types::{BinaryName, Body, Carry, InstrId, ValueName};
use std::collections::{BTreeSet, HashMap};

/// A line in one round of a loop, or the end of a round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    /// Counted from 0.
    pub round: usize,
    /// Its number among the lines of the body. `None` for the end of the round, where what it yields becomes a part of the results.
    pub line: Option<usize>,
    /// What has to end before it begins, as places in [`Turns::all`]. All are smaller than its own.
    pub before: Vec<usize>,
}

/// Every binary does its lines in this order.
pub struct Turns<'a> {
    pub all: Vec<Turn>,
    /// The most communications of one round that wait for each other. With `ahead` as large as this, all of them can be on their way while others compute.
    pub in_a_row: usize,
    carry: &'a [Carry],
    body: &'a Body,
    made: HashMap<&'a ValueName, usize>,
}

impl Placed {
    /// The binaries that communicate in this line, also in the body of a loop.
    pub fn communicates(&self) -> BTreeSet<&BinaryName> {
        self.every().into_iter().filter(|p| p.is_communication()).map(|p| &p.binary).collect()
    }

    fn is_communication(&self) -> bool {
        !matches!(self.instr.op.kind(), Kind::Compute | Kind::Load { .. } | Kind::Loop { .. })
    }

    /// `None` is the device, for all that it computes and for loops.
    pub fn lanes(&self) -> BTreeSet<Option<&BinaryName>> {
        self.communicates().into_iter().map(Some).chain((!self.is_communication()).then_some(None)).collect()
    }

    /// `None` if the line is no loop. Without `ahead`, a round begins when the one before it has ended.
    pub fn turns(&self) -> Option<Turns<'_>> {
        let (Kind::Loop { rounds, carry }, [body]) = (self.instr.op.kind(), &self.instr.bodies[..]) else { return None };
        let made = body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (&o.name, k))).collect();
        let mut turns = Turns { all: vec![], in_a_row: 0, carry, body, made };
        let order = Lines::in_block(self.binary.as_str(), &body.lines);
        let stage = turns.stages(&order);
        turns.in_a_row = body.lines.iter().zip(&stage).map(|(p, s)| s + usize::from(!p.communicates().is_empty())).max().unwrap_or(0);
        turns.all = turns.arranged(&order, &stage, rounds.count, rounds.ahead);
        Some(turns)
    }
}

impl<'a> Turns<'a> {
    /// The round that makes what a line means by `v` in this round, or `None` if it is from outside, and its name there.
    pub fn value(&self, v: &'a ValueName, round: usize) -> (Option<usize>, &'a ValueName) {
        let (mut v, mut round) = (v, round);
        while let Some(k) = self.carried(v) {
            match round.checked_sub(1) {
                None => return (None, &self.carry[k].first),
                Some(before) => (v, round) = (&self.body.yields[k], before),
            }
        }
        (self.made.contains_key(v).then_some(round), v)
    }

    fn carried(&self, v: &ValueName) -> Option<usize> {
        self.carry.iter().position(|c| c.name == *v).filter(|k| *k < self.body.yields.len())
    }

    /// For every line, how many communications of its round it comes after. A line of a binary is never in an earlier stage than the one before it, so
    /// within a round every binary keeps the order of the text.
    fn stages(&self, order: &[usize]) -> Vec<usize> {
        let lines = &self.body.lines;
        let mut stage = vec![0; lines.len()];
        let mut last = HashMap::new();
        for &k in order {
            let done = |d: usize| stage[d] + usize::from(!lines[d].communicates().is_empty());
            let needs = self.needs(&lines[k]).into_iter().map(done).max().unwrap_or(0);
            stage[k] = lines[k].lanes().iter().filter_map(|l| last.get(l)).fold(needs, |a, d| a.max(stage[*d]));
            last.extend(lines[k].lanes().into_iter().map(|l| (l, k)));
        }
        stage
    }

    /// The lines of the same round that this one waits for.
    fn needs(&self, p: &Placed) -> BTreeSet<usize> {
        let at = |b: &BinaryName, id: &InstrId| self.body.lines.iter().position(|q| q.binary == *b && q.instr.id == *id);
        let after = p.instr.after.iter().filter(|r| r.section.is_none()).filter_map(|r| at(&r.binary, &r.id));
        after.chain(p.instr.reads().into_iter().filter_map(|v| self.made.get(v).copied())).collect()
    }

    /// After how many turns the next round begins: so late that at most `ahead` others are not over then, and that what it carries is there.
    /// With three stages and `ahead=1` it is every second turn: after one turn, round 2 would begin while round 0 is in its last stage.
    fn pace(&self, stage: &[usize], ahead: usize) -> usize {
        let stages = stage.iter().max().map_or(1, |s| s + 1);
        let carried = self.body.lines.iter().zip(stage).flat_map(|(p, s)| p.instr.reads().into_iter().map(move |v| (v, *s))).filter(|(v, _)| self.carried(v).is_some());
        let waits = carried.filter_map(|(v, reads)| {
            // far enough from the first round, so that it is not what the loop begins with
            let far = self.carry.len() + 1;
            let (Some(round), from) = self.value(v, far) else { return None };
            Some((stage[self.made[from]] + 1).saturating_sub(reads).div_ceil(far - round))
        });
        waits.chain([stages.div_ceil(ahead + 1), 1]).max().unwrap_or(1)
    }

    fn arranged(&self, order: &[usize], stage: &[usize], rounds: usize, ahead: usize) -> Vec<Turn> {
        let pace = self.pace(stage, ahead);
        let mut keyed: Vec<_> = (0..rounds).flat_map(|r| order.iter().enumerate().map(move |(at, k)| (r, at, *k))).collect();
        if ahead > 0 {
            // in one turn the youngest round first, so that what the others wait for has the most time
            keyed.sort_by_key(|(r, at, k)| (r * pace + stage[*k], rounds - r, *at));
        }
        let each: Vec<_> = self.body.lines.iter().map(|p| (p.lanes(), self.needs(p), p.instr.reads())).collect();
        let mut all: Vec<Turn> = vec![];
        let (mut last, mut places, mut ends) = (HashMap::new(), HashMap::new(), vec![]);
        let mut left = vec![order.len(); rounds];
        for (round, _, k) in keyed {
            let (lanes, needs, reads) = &each[k];
            let mut before: BTreeSet<usize> = lanes.iter().filter_map(|l| last.insert(*l, all.len())).collect();
            before.extend(needs.iter().map(|n| places[&(round, *n)]));
            before.extend(reads.iter().filter_map(|v| if let (Some(r), v) = self.value(v, round) { Some(places[&(r, self.made[v])]) } else { None }));
            before.extend(round.checked_sub(ahead + 1).map(|r| ends[r]));
            places.insert((round, k), all.len());
            all.push(Turn { round, line: Some(k), before: before.into_iter().collect() });
            left[round] -= 1;
            if left[round] == 0 {
                let mine = (0..order.len()).map(|k| places[&(round, k)]).chain(ends.last().copied()).collect::<BTreeSet<usize>>();
                ends.push(all.len());
                all.push(Turn { round, line: None, before: mine.into_iter().collect() });
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// A loop `head` with these lines, where every value has the name of its line. A line that begins with `ar` communicates.
    fn read(head: &str, lines: &str, yields: &str) -> Placed {
        let write = |l: &str| {
            let (out, x) = l.split_once('=').unwrap();
            let at = |v: &str| if v.starts_with("ar") { format!("nvswitch:{v}") } else { format!("chip:{v}") };
            let after = if lines.contains(&format!("{x}=")) { format!("  after({})", at(x)) } else { String::new() };
            match out.strip_prefix("ar") {
                Some(_) => format!("    nvswitch:{out}: all_reduce {x} group=chip op=sum order=[0 1] → {out} : {{a:4}} f64 ^{after}\n"),
                None => format!("    chip:{out}: silu {x}[a] → {out} : {{a:4}} f64 ^{after}\n"),
            }
        };
        let body: String = lines.split(' ').map(write).collect();
        let results = yields.split(' ').map(|y| format!("{y}.r : {{a:4}} f64 ^")).collect::<Vec<_>>().join(", ");
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:lp1: loop {head} → {results}\n{body}    yield {}\n  return x\n", yields.replace(' ', ", "));
        crate::System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).program.instrs[0].clone()
    }

    fn name(p: &Placed, t: &Turn) -> String {
        format!("{}{}", t.line.map_or("end".to_string(), |k| p.instr.bodies[0].lines[k].instr.id.to_string()), ["₀", "₁", "₂", "₃"][t.round])
    }

    const TWO: &str = "m1=x ar1=m1 m2=ar1 ar2=m2";

    #[test_case("i:2", TWO, "ar2" => "m1₀ ar1₀ m2₀ ar2₀ end₀ m1₁ ar1₁ m2₁ ar2₁ end₁"; "round by round")]
    #[test_case("i:3 ahead=1", TWO, "ar2" => "m1₀ ar1₀ m1₁ ar1₁ m2₀ ar2₀ end₀ m1₂ ar1₂ m2₁ ar2₁ end₁ m2₂ ar2₂ end₂"; "a new round in every turn")]
    #[test_case("i:3 ahead=1", "m1=x ar1=m1 m2=ar1 ar2=m2 m3=ar2", "m3" => "m1₀ ar1₀ m2₀ ar2₀ m1₁ ar1₁ m3₀ end₀ m2₁ ar2₁ m1₂ ar1₂ m3₁ end₁ m2₂ ar2₂ m3₂ end₂"; "more stages than rounds at a time")]
    #[test_case("i:2 ahead=1 carry s=x", "m1=s ar1=m1 m2=ar1", "m2" => "m1₀ ar1₀ m2₀ end₀ m1₁ ar1₁ m2₁ end₁"; "what is carried needs the communication")]
    #[test_case("i:3 ahead=1 carry s=x", "m1=s ar1=m1 m2=ar1 ", "m1 m2" => "m1₀ ar1₀ m1₁ ar1₁ m2₀ end₀ m1₂ ar1₂ m2₁ end₁ m2₂ end₂"; "what is carried does not need it")]
    #[test_case("i:2 ahead=1", "m1=x ar1=m1 m2=ar1 m3=x", "m2 m3" => "m1₀ ar1₀ m1₁ ar1₁ m2₀ m3₀ end₀ m2₁ m3₁ end₁"; "a line that needs nothing stays behind the one before it")]
    fn the_order(head: &str, lines: &str, yields: &str) -> String {
        let p = read(head, lines.trim(), yields);
        let turns = p.turns().unwrap();
        assert!(turns.all.iter().enumerate().all(|(k, t)| t.before.iter().all(|b| *b < k)));
        turns.all.iter().map(|t| name(&p, t)).collect::<Vec<_>>().join(" ")
    }

    #[test_case("i:3 ahead=1", TWO, "ar2", "m1₂" => "m2₀ end₀"; "a round waits for the one that is too far back")]
    #[test_case("i:3 ahead=2", TWO, "ar2", "m1₂" => "m2₀"; "and not if it may be begun")]
    #[test_case("i:3 ahead=1", TWO, "ar2", "end₁" => "end₀ m1₁ ar1₁ m2₁ ar2₁"; "rounds end one after the other")]
    #[test_case("i:3 ahead=1 carry s=x", "ar1=s m1=x m2=ar1", "m1 m2", "ar1₁" => "ar1₀ m1₀"; "what a loop carries comes from the round before")]
    fn what_a_line_waits_for(head: &str, lines: &str, yields: &str, of: &str) -> String {
        let p = read(head, lines, yields);
        let all = p.turns().unwrap().all;
        let t = all.iter().find(|t| name(&p, t) == of).unwrap();
        let mut before: Vec<_> = t.before.iter().map(|b| (all[*b].round, all[*b].line, name(&p, &all[*b]))).collect();
        before.sort_by_key(|(r, k, _)| (*r, k.is_none() && of.starts_with("m1"), *k));
        before.into_iter().map(|b| b.2).collect::<Vec<_>>().join(" ")
    }

    #[test_case(TWO => 2; "one needs the other")]
    #[test_case("m1=x ar1=m1 m2=ar1 ar2=m2 m3=ar2" => 2; "a line after them")]
    #[test_case("m1=x ar1=m1 ar2=m1" => 1; "both need the same line")]
    #[test_case("m1=x m2=m1" => 0; "none")]
    fn communications_in_a_row(lines: &str) -> usize {
        read("i:2", lines, lines.rsplit(' ').next().unwrap().split('=').next().unwrap()).turns().unwrap().in_a_row
    }

    #[test_case("s", 0 => "x outside"; "the first value")]
    #[test_case("s", 2 => "m1 1"; "what the round before yielded")]
    #[test_case("t", 1 => "x outside"; "through another one, back to the first value")]
    #[test_case("t", 3 => "m1 1"; "through another one")]
    #[test_case("m1", 3 => "m1 3"; "its own")]
    #[test_case("x", 3 => "x outside"; "from outside")]
    fn values(v: &str, round: usize) -> String {
        let p = read("i:4 carry s=x, t=x", "m1=s m2=t", "m1 s");
        let (v, turns) = (v.parse().unwrap(), p.turns().unwrap());
        let (round, v) = turns.value(&v, round);
        format!("{v} {}", round.map_or("outside".to_string(), |r| r.to_string()))
    }
}
