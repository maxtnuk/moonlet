//! Executes a device program with a thread for the communication of each binary, while the device computes.

use super::board::{Board, Inputs, Needs, Numbered};
use super::line::Line;
use super::queues::Queues;
use super::rounds::Around;
use super::talk::Talk;
use super::{Ready, Watch};
use crate::exchange::Net;
use crate::store::{fits, Held, Share};
use crate::{Error, Lanes, Reason, Tensor, Transport};
use moonlet::ops::Kind;
use moonlet::verify::{busiest, Queued};
use moonlet::{BinaryName, Digit, ValueName};
use moonlet_split::MachineError;
use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};

impl<'a> Ready<'a> {
    /// Asks the transport for a [lane](Lanes) for every binary over which this program communicates, for [`Ready::overlapped`].
    /// All devices of a run have to do that at the same place, before their first line.
    ///
    /// An error if this device cannot overlap anything: if its values are in a memory of its own, or if they do not fit into its part of a memory of the
    /// topology. Values stay longer if lines overlap, so a program that keeps the rule ME4 can need too much here. If it fails, it tells the others.
    pub fn lanes(&self, transport: &mut dyn Transport) -> Result<Lanes, Error> {
        let mut find = || {
            if self.backend.backend().is_none() {
                return Err(Error::OverlapStore { backend: self.backend.name().to_string() });
            }
            self.has_room()?;
            let names: BTreeSet<_> = self.program.steps.iter().flat_map(|s| s.placed.communicates()).cloned().collect();
            transport.lanes(&names.into_iter().collect::<Vec<_>>()).map_err(Error::Lanes)
        };
        find().inspect_err(|why| transport.stop(&why.to_string()))
    }

    /// The devices that share a memory do not wait for each other, so each has only its part.
    fn has_room(&self) -> Result<(), Error> {
        let (p, m) = (self.program, &self.program.machine);
        if p.memories.is_empty() {
            return Ok(());
        }
        let (queues, local) = (Queues::of(p), p.local(self.device)?);
        let lines = p.steps.iter().zip(&queues.before).map(|(s, before)| {
            let makes = s.section == p.section && m.holds(&s.placed.instr.out.ty.owner, local)?;
            Ok(Queued { line: &s.placed, before, makes })
        }).collect::<Result<Vec<_>, MachineError>>()?;
        let count = |d: &Digit| m.pieces(std::slice::from_ref(d)).ok();
        let shares = Share::all(p);
        for b in busiest(&p.memories, &count, &lines, &p.returns)? {
            let share = shares.iter().find(|s| s.memory.name == b.memory.name).expect("it is one of them");
            if b.bytes > share.bytes() {
                let values = b.values.iter().map(|v| v.to_string()).collect();
                return Err(Error::OverlapRoom { memory: b.memory.name.clone(), line: Box::new(b.at), needs: b.bytes, has: share.bytes(), values });
            }
        }
        Ok(())
    }

    /// Like [`Ready::watched`], but the device computes while it communicates. The results are the same, to the bit.
    ///
    /// The lines are in queues: one for all that the device computes, and one for the communication of each binary, which goes over its own lane. In a queue
    /// they keep the order of the program. So that order says what can be hidden behind what.
    ///
    /// This thread computes, and every lane gets a thread for this run. The lines that `watch` is told about can overlap: after
    /// [`before`](Watch::before) of a line can come that of another one. `lanes` can be used for the next run if this one ends well.
    /// `transport` is only told if it does not.
    pub fn overlapped<W: Watch + Send>(&self, transport: &mut dyn Transport, lanes: &Lanes, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        self.in_queues(lanes, watch).inspect_err(|why| transport.stop(&why.to_string()))
    }

    fn in_queues<W: Watch + Send>(&self, lanes: &Lanes, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        let steps = &self.program.steps;
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        let queues = Queues::of(self.program);
        let talks = self.talks(&queues, around)?;

        let needs = steps.iter().zip(&queues.before).map(|(s, before)| {
            let reads: BTreeSet<_> = s.reads().into_iter().collect();
            Needs { before, reads: reads.into_iter().map(|v| (v, v)).collect() }
        });
        let halt = || lanes.halt();
        let board = Board::new(needs.collect(), [], &self.program.returns, &halt);
        let watch = Mutex::new(watch);
        // a panic with this lock can leave only `watch` itself half done, and nothing here looks into that
        let watch = || watch.lock().unwrap_or_else(PoisonError::into_inner);
        let begins = |k: usize| watch().before(k);
        let ended = |k: usize, made: Result<Vec<Tensor>, Reason>| {
            let made = made.map_err(|reason| Error::Line { line: steps[k].id(), reason })?;
            watch().after(k, &made).map_err(Error::Watch)?;
            Ok(steps[k].placed.instr.outs().map(|o| &o.name).zip(made).collect())
        };
        std::thread::scope(|s| {
            for (name, talks) in &talks {
                let (board, begins, ended) = (&board, &begins, &ended);
                s.spawn(move || {
                    board.queue(talks.iter().map(|(k, t)| (*k, t)), |k, talk, inputs, _| {
                        begins(k);
                        ended(k, Net::Lanes(lanes).with(name, |net| talk.over(&inputs, net)))
                    })
                });
            }
            board.queue(queues.compute.iter().map(|k| (*k, Line::of(&steps[*k]))), |k, line, inputs, last| {
                begins(k);
                ended(k, match line.instr.op.kind() {
                    Kind::Loop { rounds, .. } if rounds.ahead > 0 => self.turns(&steps[k].placed, inputs, around, lanes),
                    _ => self.computed(&line, around, inputs, last, &mut Net::Lanes(lanes)),
                })
            });
        });
        let values = board.kept()?;
        self.program.returns.iter().map(|v| values.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() })).collect()
    }

    fn talks<'t>(&'t self, queues: &Queues<'t>, around: Around<'t>) -> Result<Vec<(&'t BinaryName, Numbered<Talk<'t>>)>, Error> {
        let talk = |k: usize| {
            let line = Line::of(&self.program.steps[k]);
            Ok((k, Talk::new(self, &line, around).map_err(|reason| Error::Line { line: line.id, reason })?))
        };
        queues.lanes.iter().map(|(name, all)| Ok((*name, all.iter().map(|k| talk(*k)).collect::<Result<_, Error>>()?))).collect()
    }

    /// What a line makes that the device does itself, from the values that it reads. Nobody else will read the `last` ones.
    pub(super) fn computed(&self, line: &Line<'a>, around: Around, inputs: Inputs<'a>, last: &BTreeSet<&ValueName>, net: &mut Net) -> Result<Vec<Tensor>, Reason> {
        let backend = self.backend.backend().ok_or_else(|| Error::OverlapStore { backend: self.backend.name().to_string() })?;
        let mut held = Held::Host(backend, inputs);
        if let Some(made) = self.line(line, around, &|v| last.contains(v), &mut held, net)? {
            fits(line.instr, &made, around.machine)?;
            return Ok(made);
        }
        line.instr.outs().map(|o| held.get(&o.name)).collect()
    }
}
