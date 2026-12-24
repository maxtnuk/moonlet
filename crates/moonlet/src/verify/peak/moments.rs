//! Every moment that there can be in a program whose lines overlap.
//!
//! In each queue, the lines that are over are the first ones, so one number for each queue says which lines are over. Between two ends of lines, most is there when
//! every line that can be on its way is on its way. So the numbers of the queues are enough to know the most that can be there:
//!
//! ```text
//! chip      m1 m2 | m3 m4         over: 2 and 0. m3 is on its way, and so is ar1 if it only waits for m1
//! nvswitch  | ar1 ar2
//! ```

use super::beside::Overlap;
use super::walk::{Queued, Span};
use std::cmp::Reverse;
use std::collections::HashMap;

/// The number of a queue, and how many of its lines are over.
type Over = (usize, usize);

/// More moments than this are not gone through. It takes less than a second.
const MOST: usize = 1_000_000;

/// The moment with most.
pub(super) struct Moment {
    pub(super) bytes: u128,
    /// What is done then, as a step of the walk: what the device computes, if it does.
    pub(super) step: usize,
    /// What is there, as places in the list of spans.
    pub(super) there: Vec<usize>,
}

/// A line. A loop is one too.
struct Turn {
    /// Its queues, and how many lines are before it in each.
    places: Vec<Over>,
    /// What has to be over before it begins.
    needs: Vec<Over>,
    /// The most of what it makes that is there while it is on its way, and the first step with that.
    makes: u128,
    step: usize,
    /// The bytes that are still needed when it is over.
    keeps: u128,
    /// The values that it needs, as places in the list of spans.
    reads: Vec<usize>,
}

/// The lines of each queue, and the places of every line.
fn in_queues(lines: &[Queued]) -> (Vec<Vec<usize>>, Vec<Vec<Over>>) {
    let mut names = HashMap::from([(None, 0)]);
    let mut queues: Vec<Vec<usize>> = vec![vec![]];
    let places = lines.iter().enumerate().map(|(k, q)| q.line.lanes().into_iter().map(|l| {
        let n = *names.entry(l).or_insert_with(|| {
            queues.push(vec![]);
            queues.len() - 1
        });
        queues[n].push(k);
        (n, queues[n].len() - 1)
    }).collect()).collect();
    (queues, places)
}

/// What is over when `all` these lines are: the furthest of them in each queue.
fn furthest(places: &[Vec<Over>], all: &[usize]) -> Vec<Over> {
    let mut far: Vec<Over> = vec![];
    for (q, n) in all.iter().flat_map(|k| &places[*k]) {
        match far.iter_mut().find(|f| f.0 == *q) {
            Some(f) => f.1 = f.1.max(n + 1),
            None => far.push((*q, n + 1)),
        }
    }
    far
}

fn turns(lines: &[Queued], overlap: &Overlap, spans: &[Span], memory: usize, places: &[Vec<Over>]) -> Vec<Turn> {
    let mut turns: Vec<Turn> = lines.iter().enumerate().map(|(k, q)| Turn { places: places[k].clone(), needs: furthest(places, q.before), makes: 0, step: overlap.steps[k].0, keeps: 0, reads: vec![] }).collect();
    let mut comes: Vec<Vec<(usize, i128)>> = vec![vec![]; lines.len()];
    for (v, users) in overlap.needs.iter().enumerate().filter(|(v, _)| spans[*v].memory == memory) {
        let (s, by) = (&spans[v], users[0]);
        comes[by].extend([(s.from, s.each as i128), (s.to + 1, -(s.each as i128))]);
        for u in users.iter().skip(1).filter(|u| **u < lines.len()) {
            turns[*u].reads.push(v);
        }
        if users.len() > 1 {
            turns[by].keeps += s.each as u128;
        }
    }
    for (t, comes) in turns.iter_mut().zip(comes) {
        t.add_most(comes);
    }
    turns
}

impl Turn {
    /// `comes` says at which steps bytes come, and with a minus, go.
    fn add_most(&mut self, mut comes: Vec<(usize, i128)>) {
        comes.sort_unstable();
        let mut now = 0;
        for (step, n) in comes {
            now += n;
            if now as u128 > self.makes {
                (self.makes, self.step) = (now as u128, step);
            }
        }
    }
}

/// The queues of a program. How many lines are over in each of them is written as one number, the state, in which every queue has a digit of its own.
pub(super) struct Queues<'a> {
    spans: &'a [Span<'a>],
    overlap: &'a Overlap,
    memory: usize,
    turns: Vec<Turn>,
    /// The lines of each queue. Queue 0 is what the device computes.
    queues: Vec<Vec<usize>>,
    /// What one more line that is over adds to the state.
    ones: Vec<u128>,
    /// For every value, when it is gone. `None` if it is there until the end.
    gone: Vec<Option<Vec<Over>>>,
}

impl<'a> Queues<'a> {
    /// `memory` is the default one, as a place among the lines of the topology: the only one whose values can be there while other lines compute. `None` if the
    /// states are too large for a number.
    pub(super) fn new(lines: &[Queued], overlap: &'a Overlap, spans: &'a [Span<'a>], memory: usize) -> Option<Queues<'a>> {
        let (queues, places) = in_queues(lines);
        let mut one = 1u128;
        let ones = queues.iter().map(|q| {
            let this = one;
            one = one.checked_mul(q.len() as u128 + 1)?;
            Some(this)
        }).collect::<Option<Vec<_>>>()?;
        let gone = overlap.needs.iter().map(|users| (*users.last().expect("one makes it") < lines.len()).then(|| furthest(&places, users))).collect();
        let turns = turns(lines, overlap, spans, memory, &places);
        Some(Queues { spans, overlap, memory, turns, queues, ones, gone })
    }

    fn over(&self, state: u128, queue: usize) -> usize {
        (state / self.ones[queue] % (self.queues[queue].len() as u128 + 1)) as usize
    }

    fn all_over(&self, state: u128, all: &[Over]) -> bool {
        all.iter().all(|(q, n)| self.over(state, *q) >= *n)
    }

    /// The lines that can be on their way.
    fn running(&self, state: u128) -> impl Iterator<Item = usize> {
        self.queues.iter().enumerate().filter_map(move |(q, lines)| {
            let k = *lines.get(self.over(state, q))?;
            let t = &self.turns[k];
            // a loop is in several queues, and counts in the first
            (t.places[0].0 == q && self.all_over(state, &t.needs)).then_some(k)
        })
    }

    /// The moment with most, or `None` if there are too many to go through.
    pub(super) fn most(&self) -> Option<Moment> {
        self.most_of(MOST)
    }

    fn most_of(&self, limit: usize) -> Option<Moment> {
        let (mut best, mut at) = (0, 0);
        // all states with as many lines over, and the bytes that are left of these
        let mut now = HashMap::from([(0u128, 0u128)]);
        let mut count = 0;
        while !now.is_empty() {
            count += now.len();
            if count > limit {
                return None;
            }
            let mut next = HashMap::with_capacity(now.len());
            for (state, kept) in now {
                let mut bytes = kept;
                for k in self.running(state) {
                    let t = &self.turns[k];
                    bytes += t.makes;
                    let then = state + t.places.iter().map(|p| self.ones[p.0]).sum::<u128>();
                    next.entry(then).or_insert_with(|| {
                        let gone: u128 = t.reads.iter().filter(|v| self.gone[**v].as_ref().is_some_and(|g| self.all_over(then, g))).map(|v| self.spans[*v].each as u128).sum();
                        kept + t.keeps - gone
                    });
                }
                // the same one, in whatever order the states come
                if (bytes, Reverse(state)) > (best, Reverse(at)) {
                    (best, at) = (bytes, state);
                }
            }
            now = next;
        }
        // queue 0 comes first
        let running: Vec<usize> = self.running(at).collect();
        let there = (0..self.overlap.needs.len()).filter(|v| self.is_there(*v, at, &running)).collect();
        Some(Moment { bytes: best, step: self.turns[*running.first()?].step, there })
    }

    /// Whether a value is there while the `running` lines are on their way.
    fn is_there(&self, value: usize, state: u128, running: &[usize]) -> bool {
        let (s, users) = (&self.spans[value], &self.overlap.needs[value]);
        let by = &self.turns[users[0]];
        if s.memory != self.memory {
            return false;
        }
        if running.contains(&users[0]) {
            return s.from <= by.step && by.step <= s.to;
        }
        let made = by.places.iter().all(|(q, n)| self.over(state, *q) > *n);
        made && users.len() > 1 && !self.gone[value].as_ref().is_some_and(|g| self.all_over(state, g))
    }
}

#[cfg(test)]
mod tests {
    use super::super::walk::Walk;
    use super::*;
    use crate::SystemFile;
    use test_case::test_case;

    /// Three lines that compute and two messages, of which the second waits for `e1`.
    const LINES: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory ram of chip  dram size=1MiB

program
  chip:ld1: load x ← ext → x : {h:64/chip} f32
  nvswitch:g1: all_gather x group=chip axis=h order=[0 1] → y : {h:64} f32 ^  after(chip:ld1)
  chip:e1: silu x[h/chip] → u : {h:64/chip} f32  after(chip:ld1)
  nvswitch:g2: all_gather x group=chip axis=h order=[0 1] → z : {h:64} f32 ^  after(chip:e1)
  chip:e2: silu u[h/chip] → w : {h:64/chip} f32  after(chip:e1)
  return w
";

    /// The lines that are over: none, `ld1` with 0 or 1 messages, and `ld1 e1` and all three with 0 to 2 each, which makes 9. Nobody reads y and z, so they are
    /// never there together: with x, u and w and one of them there are 3 × 128 + 256 bytes.
    #[test_case(9 => Some((640, "chip:e2".to_string(), "x y u w".to_string())); "all of them")]
    #[test_case(8 => None; "one too many")]
    fn every_moment(limit: usize) -> Option<(u128, String, String)> {
        found(LINES, &[&[], &[0], &[0], &[2, 0, 1], &[2]], limit)
    }

    /// A loop is in both queues, and one line. While it is on its way there are x, y, p and q: 128 + 256 + 64 + 128 bytes.
    #[test]
    fn a_loop_is_one_line() {
        let lines = "  chip:ld1: load x ← ext → x : {h:64/chip} f32
  chip:lp1: loop i:2 → y : {h:64} f32 ^  after(chip:ld1)
    chip:e1: silu x[h/(chip·i)] → p : {h:64/(chip·i)} f32
    nvswitch:g1: all_gather p group=chip axis=h order=[0 1] → q : {h:64/i} f32 ^chip  after(chip:e1)
    yield q
  return y
";
        let text = format!("{}{lines}", LINES.split_inclusive("program\n").next().unwrap());
        assert_eq!(found(&text, &[&[], &[0]], 3), Some((576, "nvswitch:g1".to_string(), "x y p q".to_string())));
    }

    fn found(text: &str, before: &[&[usize]], limit: usize) -> Option<(u128, String, String)> {
        let file = SystemFile::parse("x", text).unwrap_or_else(|e| panic!("{e}"));
        let (lines, levels) = (&file.sections[0].program.instrs, file.levels(0).unwrap());
        let queued: Vec<Queued> = lines.iter().zip(before).map(|(line, before)| Queued { line, before, makes: true }).collect();
        let count = |d: &crate::Digit| levels.count(d);
        let mut walk = Walk::new(&file.topology.memories, &count, 0);
        let overlap = walk.queues(&queued, &file.sections[0].returns).unwrap();
        let (steps, spans) = walk.end(&[]);
        let most = Queues::new(&queued, &overlap, &spans.all, 0).unwrap().most_of(limit)?;
        let there: Vec<String> = most.there.iter().map(|v| spans.all[*v].value.to_string()).collect();
        Some((most.bytes, steps[most.step].round.at().to_string(), there.join(" ")))
    }
}
