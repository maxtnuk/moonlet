//! Executes a device program with a thread for the communication of each binary, while the device computes.

use super::line::Line;
use super::queues::{binaries, Queues};
use super::rounds::Around;
use super::talk::Talk;
use super::{Ready, Watch};
use crate::exchange::Net;
use crate::store::{fits, Held};
use crate::{Error, Lanes, Reason, Tensor, Transport};
use moonlet::ValueName;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// What the threads of one run share. A thread has the lock only to look, never while it computes or waits for others.
struct Run<'r, 'w, 'a, W> {
    queues: &'r Queues<'a>,
    now: Mutex<Now<'a>>,
    changed: Condvar,
    lanes: &'r Lanes,
    watch: Mutex<&'w mut W>,
}

struct Now<'a> {
    values: HashMap<&'a ValueName, Tensor>,
    /// How many lines have not yet begun to read a value. A returned value is read once more, at the end.
    readers: HashMap<&'a ValueName, usize>,
    ended: Vec<bool>,
    /// No line begins any more.
    over: bool,
    /// The first thing that went wrong. What goes wrong later is only a consequence.
    failed: Option<Error>,
}

impl<'a> Ready<'a> {
    /// Asks the transport for a [lane](Lanes) for every binary over which this program communicates, for [`Ready::overlapped`].
    /// All devices of a run have to do that at the same place, before their first line.
    ///
    /// An error if this device cannot overlap anything: if its values are in a memory of its own, or if the topology says how large its memories
    /// are. Values stay longer if lines overlap, and nobody has counted (ME4) whether they fit then. If it fails, it tells the others.
    pub fn lanes(&self, transport: &mut dyn Transport) -> Result<Lanes, Error> {
        let mut find = || {
            if self.backend.backend().is_none() {
                return Err(Error::OverlapStore { backend: self.backend.name().to_string() });
            }
            if let Some(m) = self.program.memories.first() {
                return Err(Error::OverlapMemory { memory: m.name.clone() });
            }
            let names: BTreeSet<_> = self.program.steps.iter().flat_map(binaries).cloned().collect();
            transport.lanes(&names.into_iter().collect::<Vec<_>>()).map_err(Error::Lanes)
        };
        find().inspect_err(|why| transport.stop(&why.to_string()))
    }

    /// Like [`Ready::watched`], but the device computes while it communicates. The results are the same, to the bit.
    ///
    /// The lines are in queues: one for all that the device computes, and one for the communication of each binary, which goes over its own lane. In a queue
    /// they keep the order of the program. So that order says what can be hidden behind what.
    ///
    /// This thread computes, and every lane gets a thread for this run. The lines that `watch` is told about can overlap: after
    /// [`before`](Watch::before) of a line can come that of another one. `lanes` can be used for the next run if this one ends well. `transport` is only told if it does not.
    pub fn overlapped<W: Watch + Send>(&self, transport: &mut dyn Transport, lanes: &Lanes, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        self.in_queues(lanes, watch).inspect_err(|why| transport.stop(&why.to_string()))
    }

    fn in_queues<W: Watch + Send>(&self, lanes: &Lanes, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        let steps = &self.program.steps;
        let line = |k: usize| Line { id: steps[k].id(), instr: &steps[k].placed.instr, step: Some(&steps[k]) };
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        let backend = self.backend.backend().ok_or_else(|| Error::OverlapStore { backend: self.backend.name().to_string() })?;
        let queues = Queues::of(self.program);
        let talk = |k: usize| Ok((k, Talk::new(self, &line(k), around).map_err(|reason| Error::Line { line: steps[k].id(), reason })?));
        let talks = queues.lanes.iter().map(|(name, all)| Ok((*name, all.iter().map(|k| talk(*k)).collect::<Result<Vec<_>, Error>>()?))).collect::<Result<Vec<_>, Error>>()?;

        let mut readers = HashMap::new();
        steps.iter().flat_map(|s| s.reads().into_iter().collect::<BTreeSet<_>>()).chain(&self.program.returns).for_each(|v| *readers.entry(v).or_default() += 1);
        let now = Now { values: HashMap::new(), readers, ended: vec![false; steps.len()], over: false, failed: None };
        let run = Run { queues: &queues, now: Mutex::new(now), changed: Condvar::new(), lanes, watch: Mutex::new(watch) };
        let (program, machine) = (self.program, &self.program.machine);
        std::thread::scope(|s| {
            for (name, talks) in &talks {
                let run = &run;
                s.spawn(move || {
                    run.queue(talks.iter().map(|(k, t)| (*k, t)), program, |talk, inputs, _| {
                        let mut get = |v: &ValueName| inputs.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() }.into());
                        let made = talk.run(&mut get, &mut **lanes.lane(name)?)?;
                        fits(talk.instr(), &made, machine)?;
                        Ok(made)
                    })
                });
            }
            run.queue(queues.compute.iter().map(|k| (*k, line(*k))), program, |line, inputs, last| {
                let instr = line.instr;
                let mut held = Held::Host(backend, inputs);
                if let Some(made) = self.line(&line, around, &|v| last.contains(v), &mut held, &mut Net::Lanes(lanes))? {
                    fits(instr, &made, machine)?;
                    return Ok(made);
                }
                instr.outs().map(|o| held.get(&o.name)).collect()
            });
        });
        let mut now = run.now.into_inner().unwrap_or_else(PoisonError::into_inner);
        match now.failed.take() {
            Some(e) => Err(e),
            None => program.returns.iter().map(|v| now.values.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() })).collect(),
        }
    }
}

impl<'w, 'a, W: Watch> Run<'_, 'w, 'a, W> {
    /// Does the lines of one queue, one after the other. `work` gets the values that a line reads and the names of those that nobody else will read, and gives
    /// those that the line makes.
    fn queue<L>(&self, lines: impl Iterator<Item = (usize, L)>, program: &'a moonlet_split::DeviceProgram, mut work: impl FnMut(L, HashMap<&'a ValueName, Tensor>, &BTreeSet<&ValueName>) -> Result<Vec<Tensor>, Reason>) {
        // also if this thread panics, or the others would wait for it
        let _end = OnPanic(self);
        for (k, line) in lines {
            let step = &program.steps[k];
            let Some((inputs, last)) = self.begin(k, step.reads()) else { return };
            self.watch().before(k);
            let done = work(line, inputs, &last).map_err(|reason| Error::Line { line: step.id(), reason });
            let done = done.and_then(|made| self.watch().after(k, &made).map(|()| made).map_err(Error::Watch));
            match done {
                Ok(made) => self.end(k, step.placed.instr.outs().map(|o| &o.name).zip(made)),
                Err(e) => return self.stop(Some(e)),
            }
        }
    }

    /// Waits until the line can begin, and takes what it reads. `None` if the run is over.
    fn begin(&self, k: usize, reads: Vec<&'a ValueName>) -> Option<(HashMap<&'a ValueName, Tensor>, BTreeSet<&'a ValueName>)> {
        let waits = |now: &mut Now| !now.over && !self.queues.before[k].iter().all(|b| now.ended[*b]);
        let mut now = self.changed.wait_while(self.now(), waits).unwrap_or_else(PoisonError::into_inner);
        if now.over {
            return None;
        }
        let (mut inputs, mut last) = (HashMap::new(), BTreeSet::new());
        for v in reads {
            if inputs.contains_key(v) {
                continue;
            }
            // A value that no other line will read belongs to this one, which may write its result over it. Another line may still be reading it, and then the
            // cells are shared and are copied first (`Tensor::data_mut`). A store without such a check would have to count the lines that have ended.
            let left = now.readers.get_mut(v).map_or(0, |n| { *n -= 1; *n });
            let x = if left == 0 { last.insert(v); now.values.remove(v) } else { now.values.get(v).cloned() };
            // the line says what is missing
            inputs.extend(x.map(|x| (v, x)));
        }
        Some((inputs, last))
    }

    fn end(&self, k: usize, made: impl Iterator<Item = (&'a ValueName, Tensor)>) {
        let mut now = self.now();
        for (v, x) in made {
            if now.readers.contains_key(v) {
                now.values.insert(v, x);
            }
        }
        now.ended[k] = true;
        drop(now);
        self.changed.notify_all();
    }

    /// No line begins after this, and whoever waits in a lane stops waiting.
    fn stop(&self, why: Option<Error>) {
        let mut now = self.now();
        if now.failed.is_none() && !now.over {
            now.failed = why;
        }
        now.over = true;
        drop(now);
        self.changed.notify_all();
        self.lanes.halt();
    }

    fn now(&self) -> MutexGuard<'_, Now<'a>> {
        self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn watch(&self) -> MutexGuard<'_, &'w mut W> {
        // it is not in the middle of anything that others see
        self.watch.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct OnPanic<'s, 'r, 'w, 'a, W: Watch>(&'s Run<'r, 'w, 'a, W>);

impl<W: Watch> Drop for OnPanic<'_, '_, '_, '_, W> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop(None);
        }
    }
}
