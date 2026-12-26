//! The lines of a plan as they are done, with every round of its loops, and what each of them waits for.
//!
//! ```text
//! chip:lp1: loop i:2 ahead=1        chip      m1₀ m1₁ m2₀ m2₁
//!   m1  ar1  m2                     nvswitch      ar1₀ ar1₁          m2₀ waits for ar1₀, and m2 of round 0
//! ```
//!
//! The rules are those of `moonlet run --overlap`:
//! - A loop with `ahead` is done in the order of its [`Turns`](moonlet::Turns). The rounds of any other loop, and their lines, are done one after the other.
//! - A loop has what computes, and all binaries that it uses, for itself until it ends.
//!
//! What a loop puts together out of its rounds takes no time here.

use crate::facts::Ctx;
use crate::{Error, Fact, Round, Work};
use moonlet::ops::Kind;
use moonlet::{BinaryName, InstrRef, Placed};
use std::collections::{HashMap, HashSet};

/// A plan with more lines, every round of its loops counted, is [`Error::TooLong`].
const MOST: usize = 100_000;

pub(crate) struct Lines<'a> {
    of: Ctx,
    all: Vec<Fact>,
    /// The work and the devices of each line of the text, because it does the same in every round.
    known: HashMap<*const Placed, (Work, Vec<usize>)>,
    rounds: Vec<Round>,
    /// What used each lane last: the last lines, and the end of the last loop.
    lanes: HashMap<Option<&'a BinaryName>, (Vec<usize>, Vec<usize>)>,
}

pub(crate) struct Done {
    pub(crate) facts: Vec<Fact>,
    /// For each instruction outside of all loops, the lines that are over when it is.
    pub(crate) ends: HashMap<InstrRef, Vec<usize>>,
    /// (a line, the instruction of another program that it waits for) (GR5)
    pub(crate) outside: Vec<(usize, InstrRef)>,
}

impl<'a> Lines<'a> {
    pub(crate) fn new(of: Ctx) -> Lines<'a> {
        Lines { of, all: vec![], known: HashMap::new(), rounds: vec![], lanes: HashMap::new() }
    }

    pub(crate) fn all(mut self, program: &'a [Placed]) -> Result<Done, Error> {
        let (mut ends, mut outside): (HashMap<InstrRef, Vec<usize>>, _) = (HashMap::new(), vec![]);
        for p in program {
            let is_loop = matches!(p.instr.op.kind(), Kind::Loop { .. });
            // the verifier has seen that the instructions in `after` are there
            let mut before: Vec<usize> = p.instr.after.iter().filter_map(|a| ends.get(a)).flatten().copied().collect();
            for lane in p.lanes() {
                let Some((last, of_loop)) = self.lanes.get(&lane) else { continue };
                before.extend(if is_loop { last } else { of_loop });
            }
            let mut seen = HashSet::new();
            before.retain(|k| seen.insert(*k));
            let end = self.line(p, before)?;
            outside.extend(p.instr.after.iter().filter(|a| a.section.is_some()).flat_map(|a| end.iter().map(|k| (*k, a.clone()))));
            for lane in p.lanes() {
                let (mut last, of_loop) = self.lanes.remove(&lane).unwrap_or_default();
                last.extend(&end);
                self.lanes.insert(lane, (self.last(last), if is_loop { end.clone() } else { of_loop }));
            }
            ends.insert(p.at(), end);
        }
        Ok(Done { facts: self.all, ends, outside })
    }

    /// `before` → the lines that are over when `p` is.
    fn line(&mut self, p: &'a Placed, before: Vec<usize>) -> Result<Vec<usize>, Error> {
        let (Kind::Loop { rounds, .. }, [body]) = (p.instr.op.kind(), &p.instr.bodies[..]) else { return Ok(vec![self.one(p, before)?]) };
        if rounds.count.saturating_mul(body.lines.len()) > MOST {
            return Err(Error::TooLong { most: MOST });
        }
        let Some(turns) = p.turns() else { return Err(Error::Loop) };
        self.of.loops.push((rounds.name.clone(), rounds.count));
        let mut ends: Vec<Vec<usize>> = vec![];
        for t in &turns.all {
            let mut waits: Vec<usize> = t.before.iter().flat_map(|b| &ends[*b]).copied().collect();
            if t.round == 0 {
                // in every lane, later rounds come after this one
                waits.extend(&before);
            }
            if rounds.ahead == 0 {
                waits.extend(ends.last().into_iter().flatten());
            }
            let waits = self.last(waits);
            let end = match t.line {
                None => waits,
                Some(line) => {
                    self.rounds.push(Round { of: p.at().to_string(), number: rounds.first + t.round, line });
                    let end = self.line(&body.lines[line], waits)?;
                    self.rounds.pop();
                    end
                }
            };
            ends.push(end);
        }
        self.of.loops.pop();
        Ok(ends.pop().unwrap_or(before))
    }

    fn one(&mut self, p: &Placed, after: Vec<usize>) -> Result<usize, Error> {
        if self.all.len() == MOST {
            return Err(Error::TooLong { most: MOST });
        }
        let at = p.at().to_string();
        let (work, devices) = match self.known.get(&std::ptr::from_ref(p)) {
            Some(known) => known.clone(),
            None => {
                let new = self.of.work(p).map_err(|e| Error::Instruction { at: at.clone(), reason: e.into() })?;
                self.known.insert(std::ptr::from_ref(p), new.clone());
                new
            }
        };
        self.all.push(Fact { at, binary: p.binary.to_string(), work, rounds: self.rounds.clone(), after, devices });
        Ok(self.all.len() - 1)
    }

    /// Without those that are surely over when another one of them is: a later one in the same lane, on the same devices.
    fn last(&self, mut some: Vec<usize>) -> Vec<usize> {
        some.sort_unstable();
        some.dedup();
        let lane = |k: usize| matches!(self.all[k].work, Work::Comm(_)).then_some(&self.all[k].binary);
        let on = |a: usize, b: usize| self.all[a].devices == self.all[b].devices || self.all[a].devices.iter().all(|d| self.all[b].devices.contains(d));
        let over = |i: usize| some[i + 1..].iter().any(|b| lane(*b) == lane(some[i]) && on(some[i], *b));
        (0..some.len()).filter(|i| !over(*i)).map(|i| some[i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::facts;
    use moonlet::System;
    use test_case::test_case;

    #[test_case("" => "ld1:; ld2:; e5: 1; e6: 1; e1₀: 1 2 3; ag1₀: 4; e2₀: 4 5; e1₁: 5 6; ag1₁: 5 7; e2₁: 7 8; e4: 8 9"; "one line after the other")]
    #[test_case(" ahead=1" => "ld1:; ld2:; e5: 1; e6: 1; e1₀: 1 2 3; ag1₀: 4; e2₀: 4; e1₁: 6; ag1₁: 5 7; e2₁: 7; e4: 8 9"; "computing goes on")]
    fn what_a_line_waits_for(ahead: &str) -> String {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:4, h:4/chip}} f64
  chip:ld2: load o ← ext → o : {{h:4}} f64 ^
  chip:e5: silu o[h] → a : {{h:4}} f64 @chip:0  after(chip:ld2)
  chip:e6: silu o[h] → b : {{h:4}} f64 @chip:1  after(chip:ld2)
  chip:lp1: loop i:2{ahead} → y : {{t:4, h:4}} f64 ^, z : {{t:4, h:4/chip}} f64  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → p : {{t:4/i, h:4/chip}} f64
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1] → q : {{t:4/i, h:4}} f64 ^  after(chip:e1)
    chip:e2: silu p[t/i, h/chip] → r : {{t:4/i, h:4/chip}} f64  after(chip:e1)
    yield q, r
  chip:e4: silu y[t, h] → w : {{t:4, h:4}} f64 ^  after(chip:lp1)
  return w, z
");
        let all = facts(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let line = |f: &crate::Fact| {
            let after: String = f.after.iter().map(|k| format!(" {k}")).collect();
            format!("{}{}:{after}", f.at.split_once(':').unwrap().1, f.rounds.first().map_or("", |r| ["₀", "₁"][r.number]))
        };
        all.iter().map(line).collect::<Vec<_>>().join("; ")
    }
}
