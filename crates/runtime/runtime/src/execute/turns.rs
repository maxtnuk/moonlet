//! Executes a loop whose rounds overlap: `loop i:8 ahead=2`.

use super::board::{Board, Needs};
use super::line::Line;
use super::rounds::{cells, Around, Round};
use super::talk::Talk;
use super::Ready;
use crate::exchange::Net;
use crate::{Error, Format, Lanes, Reason, Tensor};
use moonlet::ops::Kind;
use moonlet::{Placed, Turn, ValueName};
use std::collections::{BTreeSet, HashMap};

impl<'a> Ready<'a> {
    /// The results of the loop. The rounds are done in the order of [`Placed::turns`], in which every binary has its own queue. This thread computes. One more
    /// puts the results together, round after round, so a sum has the same bits as without `ahead`.
    ///
    /// The loop has the lanes of its binaries for itself. A loop inside of it is one line, and its rounds do not overlap.
    pub(super) fn turns(&self, p: &'a Placed, inputs: HashMap<&'a ValueName, Tensor>, around: Around, lanes: &Lanes) -> Result<Vec<Tensor>, Reason> {
        let i = &p.instr;
        let (Kind::Loop { rounds, carry }, Some(body), Some(turns)) = (i.op.kind(), i.bodies.first(), p.turns()) else { return Err(Error::NoRounds.into()) };
        let carried = i.carried();
        let values = around.values.inside(i, &carried);
        let machines: Vec<_> = (0..rounds.count).map(|n| around.machine.in_round(&rounds.name, rounds.count, n)).collect();
        let numbers: Vec<_> = (0..rounds.count).map(|n| [around.rounds, &[Round { line: &i.id, name: &rounds.name, number: rounds.first + n }]].concat()).collect();
        let inside = |n: usize| Around { machine: &machines[n], values: &values, rounds: &numbers[n] };
        let failed = |t: &Turn, line: &Line, reason| Error::Round { name: rounds.name.clone(), round: rounds.first + t.round, line: line.id.clone().into(), reason };

        let whole: Vec<_> = i.outs().skip(carry.len()).collect();
        let (next, parts) = body.yields.split_at(carry.len());
        let needs = turns.all.iter().map(|t| {
            let reads: BTreeSet<_> = t.line.map_or_else(|| parts.iter().collect(), |k| body.lines[k].instr.reads().into_iter().collect());
            Needs { before: &t.before, reads: reads.into_iter().map(|v| (v, turns.value(v, t.round))).collect() }
        });
        let kept: Vec<_> = next.iter().map(|v| turns.value(v, rounds.count - 1)).collect();
        let halt = || lanes.halt();
        let board = Board::new(needs.collect(), inputs.into_iter().map(|(v, x)| ((None, v), x)), kept.iter().copied(), &halt);

        let line = |k: usize| Line::inside(self.program, &body.lines[k]);
        let named = |t: &Turn, k: usize, made: Vec<Tensor>| body.lines[k].instr.outs().map(|o| (Some(t.round), &o.name)).zip(made).collect();
        // the turns of one queue, and nothing of the ends of rounds
        let of = |lane| turns.all.iter().enumerate().filter_map(move |(at, t)| t.line.filter(|k| body.lines[*k].lanes().contains(&lane)).map(|k| (at, (t, k))));
        let this = &Line::inside(self.program, p);
        let mut talks = vec![];
        for name in p.communicates() {
            // a loop with communication is done where the device computes
            let own = of(Some(name)).filter(|(_, (_, k))| !body.lines[*k].lanes().contains(&None));
            let all = own.map(|(at, (t, k))| Ok((at, (t, k, Talk::new(self, &line(k), inside(t.round)).map_err(|e| failed(t, &line(k), e))?)))).collect::<Result<Vec<_>, Error>>()?;
            talks.push((name, all));
        }
        let mut results = whole.iter().map(|r| Ok((Tensor::full(around.machine.local_shape(&r.ty)?, 0.0), Format::on(self.backend, &r.ty)?))).collect::<Result<Vec<_>, Reason>>()?;
        std::thread::scope(|s| {
            for (name, talks) in &talks {
                let (board, named, failed, line) = (&board, &named, &failed, &line);
                s.spawn(move || {
                    board.queue(talks.iter().map(|(at, t)| (*at, t)), |_, (t, k, talk), inputs, _| {
                        let made = lanes.lane(name).map_err(Reason::from).and_then(|mut lane| talk.over(&inputs, &mut **lane));
                        Ok(named(t, *k, made.map_err(|e| failed(t, &line(*k), e))?))
                    })
                });
            }
            let (board, results, turns, inside, failed) = (&board, &mut results, &turns, &inside, &failed);
            s.spawn(move || {
                let ends = turns.all.iter().enumerate().filter(|(_, t)| t.line.is_none());
                board.queue(ends, |_, t, inputs, _| {
                    let mut join = || {
                        for (v, (x, format)) in parts.iter().zip(results.iter_mut()) {
                            let none = || Error::NotHere { value: v.clone() };
                            let (part, around) = (inputs.get(v).ok_or_else(none)?, inside(t.round));
                            let (cells, adds) = cells(&around.values.get(v).ok_or_else(none)?.ty, &rounds.name, t.round, around.machine)?;
                            if adds {
                                *x = format.sum(std::mem::replace(x, Tensor::new(vec![0], vec![])), part)?;
                            } else {
                                x.put(&cells.iter().map(|c| c.start).collect::<Vec<_>>(), part);
                            }
                        }
                        Ok(vec![])
                    };
                    join().map_err(|e| failed(t, this, e))
                });
            });
            board.queue(of(None), |_, (t, k), inputs, last| {
                let made = self.computed(&line(k), inside(t.round), inputs, last, &mut Net::Lanes(lanes));
                Ok(named(t, k, made.map_err(|e| failed(t, &line(k), e))?))
            });
        });
        let values = board.kept()?;
        let through = kept.iter().map(|k| values.get(k).cloned().ok_or_else(|| Error::NotHere { value: k.1.clone() }));
        Ok(through.chain(results.into_iter().map(|(x, _)| Ok(x))).collect::<Result<_, _>>()?)
    }
}
