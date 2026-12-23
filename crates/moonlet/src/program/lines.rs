//! The canonical order of lines (SPEC 1.2).

use crate::system::{Part, Placed};
use crate::types::{BinaryName, InstrId, Name};
use std::collections::{BTreeMap, HashMap};

/// The canonical order of lines that belong together: a program, or the lines inside of an instruction.
pub(crate) fn in_block(leaf: &str, lines: &[Placed]) -> Vec<usize> {
    Lines { items: lines.iter().map(|p| (0, p)).collect(), leaves: vec![leaf], names: vec![None] }.order()
}

/// The canonical order of all programs of a file together, as (program, instruction). `device` is the kind of device of an unnamed program.
pub(crate) fn order(device: &Name, parts: &[Part]) -> Vec<(usize, usize)> {
    let all = Lines {
        items: parts.iter().enumerate().flat_map(|(k, p)| p.program.instrs.iter().map(move |i| (k, i))).collect(),
        leaves: parts.iter().map(|p| p.head.map_or(device, |h| &h.on.kind).as_str()).collect(),
        names: parts.iter().map(|p| p.name()).collect(),
    };
    let starts: Vec<usize> = parts.iter().scan(0, |at, p| Some(std::mem::replace(at, *at + p.program.instrs.len()))).collect();
    all.order().into_iter().map(|i| (all.items[i].0, i - starts[all.items[i].0])).collect()
}

/// The instructions of all programs of a file, one program after the other.
struct Lines<'a> {
    /// (program, instruction)
    items: Vec<(usize, &'a Placed)>,
    /// The binary that computes, per program.
    leaves: Vec<&'a str>,
    names: Vec<Option<&'a Name>>,
}

impl Lines<'_> {
    fn order(&self) -> Vec<usize> {
        let (waits, readers) = self.waiting();
        let queues = self.queues(0..self.items.len());
        // If the order within a binary contradicts after, one pass corrects it, but only a second pass from the corrected
        // order gives an order that stays fixed when repeated. If nothing contradicts, the first pass changes no queue.
        let once = merge(&queues, waits.clone(), &readers);
        let again = self.queues(once.iter().copied());
        if again == queues { once } else { merge(&again, waits, &readers) }
    }

    /// The instructions of every binary, in the order of `seq`: the leaf last, then in the order of the programs, then by name.
    fn queues(&self, seq: impl Iterator<Item = usize>) -> Vec<Vec<usize>> {
        let mut queues: BTreeMap<(bool, usize, &BinaryName), Vec<usize>> = BTreeMap::new();
        for i in seq {
            let (k, p) = self.items[i];
            queues.entry((p.binary.as_str() == self.leaves[k], k, &p.binary)).or_default().push(i);
        }
        queues.into_values().collect()
    }

    /// For how many instructions each one waits, and which ones wait for it. An after that names a missing one (F5) is not waited for.
    fn waiting(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let n = self.items.len();
        let mut by_id: HashMap<(usize, &BinaryName, &InstrId), Vec<usize>> = HashMap::with_capacity(n);
        for (i, (k, p)) in self.items.iter().enumerate() {
            by_id.entry((*k, &p.binary, &p.instr.id)).or_default().push(i);
        }
        let (mut waits, mut readers) = (vec![0; n], vec![vec![]; n]);
        for (i, (k, p)) in self.items.iter().enumerate() {
            for r in &p.instr.after {
                let at = r.section.as_ref().map_or(Some(*k), |s| self.names.iter().position(|n| *n == Some(s)));
                for &d in at.and_then(|at| by_id.get(&(at, &r.binary, &r.id))).into_iter().flatten() {
                    waits[i] += 1;
                    readers[d].push(i);
                }
            }
        }
        (waits, readers)
    }
}

/// Always takes the first instruction of a queue that waits for nothing more, from the first queue that has one.
fn merge(queues: &[Vec<usize>], mut waits: Vec<usize>, readers: &[Vec<usize>]) -> Vec<usize> {
    let n = waits.len();
    let (mut out, mut done) = (Vec::with_capacity(n), vec![false; n]);
    let mut queues: Vec<(usize, &Vec<usize>)> = queues.iter().map(|q| (0, q)).collect();
    while out.len() < n {
        for (at, q) in &mut queues {
            while q.get(*at).is_some_and(|&i| done[i]) {
                *at += 1;
            }
        }
        let heads = || queues.iter().filter_map(|(at, q)| q.get(*at).copied());
        let rest = || queues.iter().flat_map(|(at, q)| &q[*at..]).copied();
        let next = heads()
            .find(|&i| waits[i] == 0)
            .or_else(|| rest().find(|&i| !done[i] && waits[i] == 0))
            .or_else(|| heads().next()) // an after cycle (F6)
            .expect("while instructions remain, some binary has a first one");
        done[next] = true;
        out.push(next);
        for &r in &readers[next] {
            waits[r] -= 1;
        }
    }
    out
}
