//! Executes a loop whose rounds overlap: `loop i:8 ahead=2`.

use super::board::{Board, Inputs, Needs, Numbered};
use super::line::Line;
use super::rounds::{cells, Around, Round};
use super::talk::Talk;
use super::Ready;
use crate::exchange::Net;
use crate::{Error, Format, Lanes, Reason, Tensor};
use moonlet::ops::Kind;
use moonlet::{BinaryName, Body, Placed, Rounds, Turn, Turns, ValueName};
use moonlet_split::{DeviceProgram, Machine, Values};
use std::collections::BTreeSet;

impl<'a> Ready<'a> {
    /// The results of the loop. The rounds are done in the order of [`Placed::turns`], in which every binary has its own queue. This thread computes. One more
    /// puts the results together, round after round, so a sum has the same bits as without `ahead`.
    ///
    /// ```text
    /// loop i:3 ahead=1
    ///   e1: silu … → p          chip     e1#0  e1#1        e2#0        e1#2  e2#1        e2#2
    ///   ar1: all_gather p → g   nvswitch       ar1#0 ar1#0 ar1#1 ar1#1       ar1#2 ar1#2
    ///   e2: silu g → w          results                          #0                #1          #2
    ///   yield w
    /// ```
    ///
    /// Round 2 begins when round 0 has ended, as `ahead=1` says.
    ///
    /// The loop has the lanes of its binaries for itself. A loop inside of it is one line, and its rounds do not overlap.
    pub(super) fn turns(&self, p: &'a Placed, inputs: Inputs<'a>, around: Around, lanes: &Lanes) -> Result<Vec<Tensor>, Reason> {
        let i = &p.instr;
        let (Kind::Loop { rounds, carry }, Some(body), Some(turns)) = (i.op.kind(), i.bodies.first(), p.turns()) else { return Err(Error::NoRounds.into()) };
        let carried = i.carried();
        let values = &around.values.inside(i, &carried);
        let machines = (0..rounds.count).map(|n| around.machine.in_round(&rounds.name, rounds.count, n)).collect();
        let numbers = (0..rounds.count).map(|n| [around.rounds, &[Round { line: &i.id, name: &rounds.name, number: rounds.first + n }]].concat()).collect();
        let (next, parts) = body.yields.split_at(carry.len());
        let all = Loop { program: self.program, placed: p, rounds, body, parts, turns, values, machines, numbers };

        let kept: Vec<_> = next.iter().map(|v| all.turns.value(v, rounds.count - 1)).collect();
        let halt = || lanes.halt();
        let board = Board::new(all.needs(), inputs.into_iter().map(|(v, x)| ((None, v), x)), kept.iter().copied(), &halt);
        let talks = p.communicates().into_iter().map(|name| Ok((name, all.talks(self, name)?))).collect::<Result<Vec<_>, Error>>()?;
        let whole = i.outs().skip(carry.len());
        let mut results = whole.map(|r| Ok((Tensor::full(around.machine.local_shape(&r.ty)?, 0.0), Format::on(self.backend, &r.ty)?))).collect::<Result<Vec<_>, Reason>>()?;
        std::thread::scope(|s| {
            let (board, all, results) = (&board, &all, &mut results);
            for (name, talks) in &talks {
                s.spawn(move || {
                    board.queue(talks.iter().map(|(at, t)| (*at, t)), |_, (t, talk), inputs, _| {
                        all.made(t, Net::Lanes(lanes).with(name, |net| talk.over(&inputs, net)))
                    })
                });
            }
            s.spawn(move || board.queue(all.ends(), |_, t, inputs, _| all.join(t, &inputs, results).map(|()| vec![]).map_err(|e| all.failed(t, e))));
            board.queue(all.queue(None), |_, (t, line), inputs, last| {
                all.made(t, self.computed(&line, all.inside(t.round), inputs, last, &mut Net::Lanes(lanes)))
            });
        });
        let values = board.kept()?;
        let through = kept.iter().map(|k| values.get(k).cloned().ok_or_else(|| Error::NotHere { value: k.1.clone() }));
        Ok(through.chain(results.into_iter().map(|(x, _)| Ok(x))).collect::<Result<_, _>>()?)
    }
}

/// The round that makes a value, or `None` if it is from outside, and its name there.
type Key<'a> = (Option<usize>, &'a ValueName);

/// What the threads of a loop share. `machines` and `numbers` have one entry for every round.
struct Loop<'l, 'a> {
    program: &'a DeviceProgram,
    placed: &'a Placed,
    rounds: &'a Rounds,
    body: &'a Body,
    /// The yielded values that become parts of the results.
    parts: &'a [ValueName],
    turns: Turns<'a>,
    values: &'l Values<'l>,
    machines: Vec<Machine>,
    numbers: Vec<Vec<Round<'l>>>,
}

impl<'a> Loop<'_, 'a> {
    fn needs(&self) -> Vec<Needs<'_, Key<'a>>> {
        let needs = self.turns.all.iter().map(|t| {
            let reads: BTreeSet<&'a ValueName> = t.line.map_or_else(|| self.parts.iter().collect(), |k| self.body.lines[k].instr.reads().into_iter().collect());
            Needs { before: &t.before, reads: reads.into_iter().map(|v| (v, self.turns.value(v, t.round))).collect() }
        });
        needs.collect()
    }

    /// The turns of one queue with their places, without the ends of rounds.
    fn queue(&self, lane: Option<&BinaryName>) -> impl Iterator<Item = (usize, (&Turn, Line<'a>))> {
        let all = self.turns.all.iter().enumerate().filter_map(|(at, t)| Some((at, t, &self.body.lines[t.line?])));
        all.filter(move |(_, _, p)| p.lanes().contains(&lane)).map(|(at, t, p)| (at, (t, Line::inside(self.program, p))))
    }

    fn ends(&self) -> impl Iterator<Item = (usize, &Turn)> {
        self.turns.all.iter().enumerate().filter(|(_, t)| t.line.is_none())
    }

    /// The communication over the lane `name`, without that of a loop inside of this one: it is done where the device computes.
    fn talks<'t>(&'t self, ready: &'t Ready<'_>, name: &BinaryName) -> Result<Numbered<(&'t Turn, Talk<'t>)>, Error> {
        let own = self.queue(Some(name)).filter(|(_, (t, _))| t.line.is_some_and(|k| !self.body.lines[k].lanes().contains(&None)));
        own.map(|(at, (t, line))| Ok((at, (t, Talk::new(ready, &line, self.inside(t.round)).map_err(|e| self.failed(t, e))?)))).collect()
    }

    fn inside(&self, round: usize) -> Around<'_> {
        Around { machine: &self.machines[round], values: self.values, rounds: &self.numbers[round] }
    }

    fn made(&self, t: &Turn, made: Result<Vec<Tensor>, Reason>) -> Result<Vec<(Key<'a>, Tensor)>, Error> {
        let made = made.map_err(|e| self.failed(t, e))?;
        let outs = t.line.into_iter().flat_map(|k| self.body.lines[k].instr.outs());
        Ok(outs.map(|o| (Some(t.round), &o.name)).zip(made).collect())
    }

    /// Makes what a round yields a part of the results.
    fn join(&self, t: &Turn, inputs: &Inputs, results: &mut [(Tensor, Format)]) -> Result<(), Reason> {
        let around = self.inside(t.round);
        for (v, (x, format)) in self.parts.iter().zip(results) {
            let none = || Error::NotHere { value: v.clone() };
            let (part, ty) = (inputs.get(v).ok_or_else(none)?, &around.values.get(v).ok_or_else(none)?.ty);
            let (cells, adds) = cells(ty, &self.rounds.name, t.round, around.machine)?;
            if adds {
                *x = format.sum(std::mem::replace(x, Tensor::new(vec![0], vec![])), part)?;
            } else {
                x.put(&cells.iter().map(|c| c.start).collect::<Vec<_>>(), part);
            }
        }
        Ok(())
    }

    /// The end of a round has no line of its own, so its errors are those of the loop.
    fn failed(&self, t: &Turn, reason: Reason) -> Error {
        let line = Line::inside(self.program, t.line.map_or(self.placed, |k| &self.body.lines[k]));
        Error::Round { name: self.rounds.name.clone(), round: self.rounds.first + t.round, line: line.id.into(), reason }
    }
}

#[cfg(test)]
mod tests {
    use crate::execute::queues::drawn;
    use moonlet_split::DeviceProgram;
    use test_case::test_case;

    /// The first is the picture at `Ready::turns`. A communication takes two units of time, and everything else one.
    #[test_case(" ahead=1" => "\
chip     e1#0  e1#1        e2#0        e1#2  e2#1        e2#2
nvswitch       ar1#0 ar1#0 ar1#1 ar1#1       ar1#2 ar1#2
results                          #0                #1          #2
"; "one round ahead")]
    #[test_case(" ahead=2" => "\
chip     e1#0  e1#1        e2#0  e1#2  e2#1        e2#2
nvswitch       ar1#0 ar1#0 ar1#1 ar1#1 ar1#2 ar1#2
results                          #0          #1          #2
"; "two rounds ahead")]
    #[test_case("" => "\
chip     e1#0              e2#0        e1#1              e2#1        e1#2              e2#2
nvswitch       ar1#0 ar1#0                   ar1#1 ar1#1                   ar1#2 ar1#2
results                          #0                            #1                            #2
"; "one round after the other")]
    fn rounds_that_overlap(ahead: &str) -> String {
        let p = DeviceProgram::parse("t", &format!("\
moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2

program
  chip:ld1: load x ← ext → x : {{a:4/chip, t:3}} f64
  chip:lp1: loop i:3{ahead} → y : {{a:4, t:3}} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/chip, t/i] → p : {{a:4/chip, t:3/i}} f64
    nvswitch:ar1: all_gather p group=chip axis=a order=[0 1] → g : {{a:4, t:3/i}} f64 ^chip  after(chip:e1)
    chip:e2: silu g[a, t/i] → w : {{a:4, t:3/i}} f64 ^chip  after(nvswitch:ar1)
    yield w
  return y
")).unwrap();
        let placed = &p.steps[1].placed;
        let lines: Vec<_> = placed.turns().unwrap().all.into_iter().map(|t| match t.line.map(|k| &placed.instr.bodies[0].lines[k]) {
            Some(l) => (format!("{}#{}", l.instr.id, t.round), vec![l.binary.to_string()], if l.lanes().contains(&None) { 1 } else { 2 }, t.before),
            None => (format!("#{}", t.round), vec!["results".to_string()], 1, t.before),
        }).collect();
        drawn(&lines)
    }
}
