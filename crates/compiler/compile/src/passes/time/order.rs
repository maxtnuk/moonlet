//! The order of the lines, and what each of them waits for.
//!
//! No times are known here, so the order is a simple one: a piece moves on by one communication in every turn. While the first piece is on its
//! way for the second time, the second one is on its way for the first time, and the device computes the third one. So a device has something
//! to do while it waits, and only about as many pieces are begun as there are communications on the way of one.

use moonlet::{InstrRef, Placed, ValueName};
use std::collections::HashMap;

/// When a line is done, the first number counting most.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) struct Key {
    pub(super) level: usize,
    /// For a line that is done once: whether it comes after the pieces of its level.
    pub(super) late: bool,
    /// The number of the piece, and of the communications that it went through.
    pub(super) turn: usize,
    pub(super) hops: usize,
    /// In the program before this pass.
    pub(super) line: usize,
    /// Of what one line became.
    pub(super) part: usize,
}

pub(super) enum When {
    At(Key),
    /// An input, which stays before the lines that it was before.
    Load(usize),
    /// Before the first line that reads it. If nobody does, it is left out.
    Needed,
}

#[derive(Default)]
pub(super) struct Lines(Vec<(When, Placed)>);

impl Lines {
    pub(super) fn add(&mut self, when: When, line: Placed) {
        self.0.push((when, line));
    }

    /// The lines in their order. Each waits for those that make what it reads. `returns` are the values that are read after them.
    pub(super) fn arranged(self, returns: &[&ValueName]) -> Vec<Placed> {
        let (when, mut lines): (Vec<When>, Vec<Placed>) = self.0.into_iter().unzip();
        let makers: HashMap<ValueName, usize> = lines.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (o.name.clone(), k))).collect();
        let refs: Vec<InstrRef> = lines.iter().map(Placed::at).collect();
        let mut needs: Vec<Vec<usize>> = vec![];
        for p in &mut lines {
            let mut all: Vec<usize> = vec![];
            for k in p.instr.reads().into_iter().filter_map(|v| makers.get(v).copied()) {
                if !all.contains(&k) {
                    all.push(k);
                }
            }
            p.instr.after = all.iter().map(|k| refs[*k].clone()).collect();
            needs.push(all);
        }
        let mut loads: Vec<(usize, usize)> = when.iter().enumerate().filter_map(|(k, w)| if let When::Load(line) = w { Some((*line, k)) } else { None }).collect();
        let mut keyed: Vec<(Key, usize)> = when.iter().enumerate().filter_map(|(k, w)| if let When::At(key) = w { Some((*key, k)) } else { None }).collect();
        loads.sort_unstable();
        keyed.sort_unstable();
        let mut loads = loads.into_iter().peekable();
        let mut order = Order { needs: &needs, done: vec![false; lines.len()], all: vec![] };
        for (key, k) in keyed {
            while let Some((_, l)) = loads.next_if(|(line, _)| *line < key.line) {
                order.take(l);
            }
            order.take(k);
        }
        loads.for_each(|(_, l)| order.take(l));
        returns.iter().filter_map(|v| makers.get(*v)).for_each(|k| order.take(*k));
        let mut lines: Vec<Option<Placed>> = lines.into_iter().map(Some).collect();
        order.all.into_iter().filter_map(|k| lines[k].take()).collect()
    }
}

struct Order<'a> {
    needs: &'a [Vec<usize>],
    done: Vec<bool>,
    all: Vec<usize>,
}

impl Order<'_> {
    /// A line, and first those that it needs. Not with calls, because a chain can be as long as the program.
    fn take(&mut self, k: usize) {
        let mut open = vec![(k, 0)];
        while let Some((k, next)) = open.pop() {
            if next == 0 && std::mem::replace(&mut self.done[k], true) {
                continue;
            }
            match self.needs[k].get(next) {
                Some(n) => open.extend([(k, next + 1), (*n, 0)]),
                None => self.all.push(k),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str) -> Placed {
        Placed::read(text, &[]).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    /// Two pieces of `a`, then a sum of it that goes to the other devices, then `c`.
    #[test]
    fn the_second_piece_while_the_first_one_is_on_its_way() {
        let mut all = Lines::default();
        all.add(When::Load(0), line("chip:ld1: load x ← ext → x : {t:4} f32 ^"));
        for k in 0..2 {
            let at = |hops, line, part| When::At(Key { turn: k + hops, hops, line, part, ..Key::default() });
            all.add(at(1, 3, 0), line(&format!("chip:c_{k}: silu b.i{k}[t_i] → c.i{k} : {{t_i:2}} f32 ^")));
            all.add(at(0, 2, 0), line(&format!("nvswitch:b_{k}: all_reduce a.i{k} group=chip op=sum order=[0 1] → b.i{k} : {{t_i:2}} f32 ^")));
            all.add(at(0, 1, 0), line(&format!("chip:a_{k}: silu x.i{k}[t_i] → a.i{k} : {{t_i:2}} f32 +chip")));
            all.add(When::Needed, line(&format!("chip:x_{k}: cut x[t] t→t_i:2 from={} → x.i{k} : {{t_i:2}} f32 ^", 2 * k)));
        }
        all.add(When::Needed, line("chip:x_2: join c.i0[t_i], c.i1[t_i] t_i,t_i→t → c : {t:4} f32 ^"));
        let all = all.arranged(&[]);
        let ids: Vec<&str> = all.iter().map(|p| p.instr.id.name.as_str()).collect();
        assert_eq!(ids, ["ld1", "x_0", "a_0", "b_0", "x_1", "a_1", "b_1", "c_0", "c_1"]);
        assert_eq!(all[2].instr.after, [all[1].at()]);
        assert_eq!(all[1].instr.after, [all[0].at()]);
    }
}
