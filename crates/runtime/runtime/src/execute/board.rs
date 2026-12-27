//! What the threads of a device tell each other while lines overlap: which lines have ended, and the values that they made.

use crate::{Error, Tensor};
use moonlet::ValueName;
use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// Lines that wait for each other, by their numbers. A value has the name `K`, which can be another one than the line reads it by: in a loop there is one of
/// each name in every round.
///
/// A thread has the lock only to look, never while it computes or waits for others.
pub(super) struct Board<'b, K> {
    lines: Vec<Needs<'b, K>>,
    now: Mutex<Now<K>>,
    changed: Condvar,
    /// Makes whoever waits in a lane stop.
    halt: &'b (dyn Fn() + Sync),
}

/// What a line needs before it can begin.
pub(super) struct Needs<'b, K> {
    /// The lines that have to end.
    pub before: &'b [usize],
    /// Each value that it reads, once, as the line calls it.
    pub reads: Vec<(&'b ValueName, K)>,
}

struct Now<K> {
    values: HashMap<K, Tensor>,
    /// How many lines have not yet begun to read a value. One that is kept is read once more, at the end.
    readers: HashMap<K, usize>,
    ended: Vec<bool>,
    /// No line begins any more.
    over: bool,
    /// The first thing that went wrong. What goes wrong later is only a consequence.
    failed: Option<Error>,
}

/// The lines of one queue with their numbers.
pub(super) type Numbered<L> = Vec<(usize, L)>;

/// The values that a line reads, as it calls them.
pub(super) type Inputs<'b> = HashMap<&'b ValueName, Tensor>;

impl<'b, K: Copy + Eq + Hash> Board<'b, K> {
    /// `there` are the values from before the first line, and `kept` those that are asked for at the end.
    pub fn new(lines: Vec<Needs<'b, K>>, there: impl IntoIterator<Item = (K, Tensor)>, kept: impl IntoIterator<Item = K>, halt: &'b (dyn Fn() + Sync)) -> Board<'b, K> {
        let mut readers = HashMap::new();
        lines.iter().flat_map(|l| &l.reads).map(|r| r.1).chain(kept).for_each(|v| *readers.entry(v).or_default() += 1);
        let values = there.into_iter().filter(|(v, _)| readers.contains_key(v)).collect();
        let now = Now { values, readers, ended: vec![false; lines.len()], over: false, failed: None };
        Board { lines, now: Mutex::new(now), changed: Condvar::new(), halt }
    }

    /// Does the lines of one queue, one after the other. `work` gets the values that a line reads and the names of those that nobody else will read, and gives
    /// those that the line makes.
    pub fn queue<L>(&self, lines: impl Iterator<Item = (usize, L)>, mut work: impl FnMut(usize, L, Inputs<'b>, &BTreeSet<&'b ValueName>) -> Result<Vec<(K, Tensor)>, Error>) {
        // also if this thread panics, or the others would wait for it
        let _end = OnPanic(self);
        for (k, line) in lines {
            let Some((inputs, last)) = self.begin(k) else { return };
            match work(k, line, inputs, &last) {
                Ok(made) => self.end(k, made),
                Err(e) => return self.stop(Some(e)),
            }
        }
    }

    /// The values that are asked for at the end. To be called when all queues are done.
    pub fn kept(self) -> Result<HashMap<K, Tensor>, Error> {
        let now = self.now.into_inner().unwrap_or_else(PoisonError::into_inner);
        now.failed.map_or(Ok(now.values), Err)
    }

    /// Waits until the line can begin, and takes what it reads. `None` if the run is over.
    fn begin(&self, k: usize) -> Option<(Inputs<'b>, BTreeSet<&'b ValueName>)> {
        let line = &self.lines[k];
        let waits = |now: &mut Now<K>| !now.over && !line.before.iter().all(|b| now.ended[*b]);
        let mut now = self.changed.wait_while(self.now(), waits).unwrap_or_else(PoisonError::into_inner);
        if now.over {
            return None;
        }
        let (mut inputs, mut last) = (HashMap::new(), BTreeSet::new());
        for (name, v) in &line.reads {
            // A value that no other line will read belongs to this one, which may write its result over it. Another line may still be reading it, and then the
            // cells are shared and are copied first (`Tensor::data_mut`). A store without such a check would have to count the lines that have ended.
            let left = now.readers.get_mut(v).map_or(0, |n| { *n -= 1; *n });
            let x = if left == 0 { last.insert(*name); now.values.remove(v) } else { now.values.get(v).cloned() };
            // if a value is missing, the line itself fails and names it
            inputs.extend(x.map(|x| (*name, x)));
        }
        Some((inputs, last))
    }

    fn end(&self, k: usize, made: Vec<(K, Tensor)>) {
        let mut now = self.now();
        for (v, x) in made {
            if now.readers.contains_key(&v) {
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
        (self.halt)();
    }

    fn now(&self) -> MutexGuard<'_, Now<K>> {
        self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct OnPanic<'s, 'b, K: Copy + Eq + Hash>(&'s Board<'b, K>);

impl<K: Copy + Eq + Hash> Drop for OnPanic<'_, '_, K> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use test_case::test_case;

    fn x() -> ValueName {
        "x".parse().unwrap()
    }

    fn needs<'b>(before: &'b [usize], reads: &[&'b ValueName]) -> Needs<'b, &'b ValueName> {
        Needs { before, reads: reads.iter().map(|v| (*v, *v)).collect() }
    }

    /// Two lines read `x`. The first one shares it, and the last one may write over it, unless it is asked for at the end.
    #[test_case(false => vec![false, true]; "nobody else reads it")]
    #[test_case(true => vec![false, false]; "it is a result")]
    fn who_reads_a_value_last(kept: bool) -> Vec<bool> {
        let x = x();
        let halt = || panic!("nothing fails");
        let board = Board::new(vec![needs(&[], &[&x]), needs(&[0], &[&x])], [(&x, Tensor::full(vec![1], 7.0))], kept.then_some(&x), &halt);
        let mut said = vec![];
        board.queue([(0, ()), (1, ())].into_iter(), |_, (), inputs, last| {
            assert_eq!(inputs[&x].data(), [7.0]);
            said.push(last.contains(&x));
            Ok(vec![])
        });
        assert_eq!(board.kept().unwrap().len(), usize::from(kept));
        said
    }

    /// Line 1 waits for line 0, which fails or panics in another thread. It never begins, and the lanes are told.
    #[test_case(false => "`x` is not on this device"; "an error")]
    #[test_case(true => ""; "a panic")]
    fn a_queue_that_ends_ends_the_others(panics: bool) -> String {
        let halted = AtomicUsize::new(0);
        let halt = || {
            halted.fetch_add(1, Ordering::Relaxed);
        };
        let board: Board<&ValueName> = Board::new(vec![needs(&[], &[]), needs(&[0], &[])], [], [], &halt);
        std::thread::scope(|s| {
            s.spawn(|| board.queue([(1, ())].into_iter(), |_, (), _, _| panic!("line 0 has not ended")));
            let first = s.spawn(|| board.queue([(0, ())].into_iter(), |_, (), _, _| if panics { panic!("13") } else { Err(Error::NotHere { value: x() }) }));
            assert_eq!(first.join().is_err(), panics);
        });
        assert_eq!(halted.load(Ordering::Relaxed), 1);
        board.kept().map_or_else(|e| e.to_string(), |_| String::new())
    }
}
