//! Beside which lines a value can be there, if the lines of a device overlap.
//!
//! A message can take so long that the values it reads are still there when the lines after it are computed. The program in [`super`] is done like this:
//!
//! ```text
//! chip      ld1  e1  e2
//! nvswitch       g1                 begins after ld1, and nothing waits for it
//! ```
//!
//! So this is added, in parentheses, to what [`super::walk`] finds:
//!
//! ```text
//! # overlapped
//! during  x      y    u    w    bytes
//! ld1     128    ·    ·    ·    128
//! g1      128    256  ·    ·    384
//! e1      128    256  128  ·    512
//! e2      (128)  256  128  128  640
//! ```
//!
//! Each value is looked at by itself, so two can be counted together that never are. [`super::moments`] is exact.

use super::walk::Span;
use crate::system::Placed;
use crate::types::BinaryName;
use std::collections::HashMap;
use std::ops::Range;

/// Which lines need the values of a device whose lines overlap.
pub(super) struct Overlap {
    /// For each of the first spans, the lines that need it, first the one that makes it. The number after the last line stands for the end.
    pub(super) needs: Vec<Vec<usize>>,
    /// The first and the last step of every line.
    pub(super) steps: Vec<(usize, usize)>,
}

pub(super) struct Beside<'a> {
    /// The first value that is meant, as a place in the list of spans.
    begin: usize,
    times: Times<'a>,
    /// The turns that need each value, first the one that makes it.
    needs: Vec<Vec<usize>>,
}

impl<'a> Beside<'a> {
    pub(super) fn new(begin: usize) -> Beside<'a> {
        Beside { begin, times: Times::default(), needs: vec![] }
    }

    /// The next turn, which has these `steps`: a line, or the end of a round or of the program, which needs the values `yielded`.
    pub(super) fn turn(&mut self, spans: &mut [Span], steps: Range<usize>, line: Option<&'a Placed>, before: &[usize], yielded: &[usize]) {
        let at = self.times.turns.len();
        let lanes = line.map_or_else(|| vec![Lane::End], |l| l.lanes().into_iter().map(|b| b.map_or(Lane::Compute, Lane::Binary)).collect());
        self.times.add(lanes, before, line.map(|_| (steps.start, steps.end - 1)));
        self.needs.resize(spans.len() - self.begin, vec![at]);
        for (k, s) in spans[self.begin..].iter_mut().enumerate() {
            let read = yielded.contains(&(self.begin + k));
            if read {
                // at the end of the round, after its last line
                s.to = s.to.max(steps.start.saturating_sub(1));
            }
            if (read || line.is_some() && s.to >= steps.start) && self.needs[k] != [at] {
                self.needs[k].push(at);
            }
        }
    }

    pub(super) fn overlap(&self) -> Overlap {
        Overlap { needs: self.needs.clone(), steps: self.times.turns.iter().filter_map(|t| t.steps).collect() }
    }

    /// After the last turn: adds the times at which values can be there beside those that the walk has found.
    pub(super) fn end(self, spans: &mut Vec<Span>, default: usize) {
        for (k, users) in self.needs.into_iter().enumerate() {
            let s = spans[self.begin + k];
            if s.memory == default {
                spans.extend(self.times.beside(&users).into_iter().map(|(from, to)| Span { from, to, ..s }));
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Lane<'a> {
    /// It does one line at a time.
    Compute,
    Binary(&'a BinaryName),
    /// The end of a round, where the results are put together, or that of the program.
    End,
}

/// Which turns can be done at the same time: lines of a program, or of a loop in one of its rounds. A turn is given by its place in the order.
#[derive(Default)]
struct Times<'a> {
    turns: Vec<Time<'a>>,
    /// Those where the device computes.
    computes: Vec<usize>,
}

struct Time<'a> {
    lanes: Vec<Lane<'a>>,
    /// The last turn of every lane that is over when this one begins. So are those before it in its lane.
    over: HashMap<Lane<'a>, usize>,
    /// The first and the last step. None for the end of a round, which is no line.
    steps: Option<(usize, usize)>,
}

impl<'a> Times<'a> {
    fn add(&mut self, lanes: Vec<Lane<'a>>, before: &[usize], steps: Option<(usize, usize)>) {
        let at = self.turns.len();
        let mut over: HashMap<_, usize> = HashMap::new();
        for b in before {
            let earlier = &self.turns[*b];
            for (l, k) in earlier.over.iter().map(|(l, k)| (*l, *k)).chain(earlier.lanes.iter().map(|l| (*l, *b))) {
                over.entry(l).and_modify(|m| *m = k.max(*m)).or_insert(k);
            }
        }
        if lanes.contains(&Lane::Compute) {
            self.computes.push(at);
        }
        self.turns.push(Time { lanes, over, steps });
    }

    /// Whether `b` is over when `a` begins.
    fn is_over(&self, b: usize, a: usize) -> bool {
        self.turns[b].lanes.first().is_some_and(|l| self.turns[a].over.get(l).is_some_and(|k| *k >= b))
    }

    /// Whether a value can be there during turn `k`, which none of its `users` is. If `k` communicates, it stands for the time between two lines that compute,
    /// because all other moments with it are those of such lines:
    ///
    /// ```text
    /// chip      e1      e2
    /// nvswitch      g1            while e2 is done, that is the turn e2, also if g1 is still on its way
    /// ```
    fn there(&self, users: &[usize], k: usize) -> bool {
        let next = self.computes.partition_point(|c| *c < k);
        let (last, next) = match self.computes.get(next) {
            Some(c) if *c == k => return !self.is_over(k, users[0]) && users.iter().any(|u| !self.is_over(*u, k)),
            next => (self.computes[..self.computes.partition_point(|c| *c < k)].last(), next),
        };
        let made = next.is_none_or(|n| users[0] < *n);
        made && last.is_none_or(|l| users.iter().any(|u| u != l && !self.is_over(*u, *l)))
    }

    /// The steps before the first and after the last of its `users` during which a value can be there.
    fn beside(&self, users: &[usize]) -> Vec<(usize, usize)> {
        let (made, last) = (users[0], users[users.len() - 1]);
        // what the device computes is one after the other, so before the last of it that is over when the value is made, nothing is there. Nor is
        // there anything after the first of it that begins when all users are over
        let before = self.computes[..self.computes.partition_point(|c| *c < made)].iter().rev().find(|c| self.is_over(**c, made));
        let after = self.computes[self.computes.partition_point(|c| *c <= last)..].iter().find(|c| users.iter().all(|u| self.is_over(*u, **c)));
        let there = (before.map_or(0, |c| c + 1)..made).chain(last + 1..after.map_or(self.turns.len(), |c| *c)).filter(|k| self.there(users, *k));
        there.filter_map(|k| self.turns[k].steps).collect()
    }
}
