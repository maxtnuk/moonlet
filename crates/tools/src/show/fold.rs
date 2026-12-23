//! Finds the lines of a program that are repeated with another number in their names, as the layers of a model are.
//!
//! `moonlet split` writes all rounds out, and `moonlet compile` writes loops only if it is asked to. So this looks for equal lines
//! and not for loops:
//!
//! ```text
//! chip:e1@0: silu x[h] → y@0 : {h:4} f32 ^         rounds 0 to 2 of one line: `silu y@l-1[h] → y@l`.
//! chip:e1@1: silu y@0[h] → y@1 : {h:4} f32 ^       The first one reads something else, x.
//! chip:e1@2: silu y@1[h] → y@2 : {h:4} f32 ^
//! ```
//!
//! Lines are repeated if they are equal but for the numbers of the round, if they read what the same lines made, in the same round or
//! as many rounds before, and if they come in the same order. Two things may differ, because every loop has them: what the first round
//! reads, and the names of what the last round makes. [`Block::first`] and [`Block::last`] say where they do.

use crate::text::{at, named, value};
use moonlet::{BinaryName, Instr, InstrId, Layer, Name, ValueName};
use moonlet_split::{DeviceProgram, Step};
use std::cmp::Ordering;
use std::collections::HashMap;

/// Lines that follow one another, and are repeated if `times` is more than 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// The first line of the first round.
    pub start: usize,
    /// The lines of one round.
    pub lines: usize,
    pub times: usize,
}

impl Block {
    /// Line number `k` of the first round in two other rounds, or in the second and the first if there are no more.
    fn others(&self, k: usize) -> (usize, usize) {
        (k + self.lines, if self.times > 2 { k + 2 * self.lines } else { k })
    }

    /// How the bytes in the memories change from one round to the next, since only those of the first one are shown.
    pub fn changes(&self, heads: &[String], held: impl Fn(usize) -> Vec<u64>) -> String {
        let all = |m: usize| (self.start..self.start + self.lines * (self.times - 1)).map(|k| held(k + self.lines)[m].cmp(&held(k)[m])).collect::<Vec<_>>();
        heads.iter().enumerate().filter_map(|(m, head)| {
            let found = all(m);
            let less = found.contains(&Ordering::Less);
            let word = match (less, found.contains(&Ordering::Greater)) {
                (false, false) => return None,
                (true, false) => "less",
                (false, true) => "more",
                (true, true) => "other",
            };
            Some(format!("; {head}: the first time, later {word}"))
        }).collect()
    }
}

/// What a line reads: something that a line of this program made, or something from outside. Without its number.
#[derive(Clone, Copy, PartialEq, Eq)]
enum What<'a> {
    Made(&'a BinaryName, &'a Name, usize),
    Outside(&'a Name, &'a [Name]),
}

struct Line<'a> {
    step: &'a Step,
    round: Option<usize>,
    /// The instruction without the names in it.
    rest: Instr,
    reads: Vec<(What<'a>, Option<usize>)>,
}

impl Line<'_> {
    /// What it makes, with the distance of the numbers from that of its round.
    fn makes(&self) -> Vec<(&Name, &[Name], Option<isize>)> {
        self.step.placed.instr.outs().map(|o| (&o.name.base, &o.name.suffix[..], shift(number(&o.name.layer), self.round))).collect()
    }
}

/// A program, ready to be folded.
pub struct Fold<'a> {
    lines: Vec<Line<'a>>,
    makers: HashMap<&'a ValueName, (usize, usize)>,
}

fn number(l: &Option<Layer>) -> Option<usize> {
    if let Some(Layer::Number(k)) = l { Some(*k) } else { None }
}

impl<'a> Fold<'a> {
    pub fn new(p: &'a DeviceProgram) -> Fold<'a> {
        let own = p.steps.iter().enumerate().filter(|(_, s)| s.section == p.section);
        let makers: HashMap<_, _> = own.flat_map(|(k, s)| s.placed.instr.outs().enumerate().map(move |(n, o)| (&o.name, (k, n)))).collect();
        let lines = p.steps.iter().map(|step| {
            let i = &step.placed.instr;
            let here = step.reads();
            let reads = i.op.operands().iter().map(|o| match makers.get(&o.value).filter(|_| here.contains(&&o.value)) {
                Some((k, n)) => {
                    let by = &p.steps[*k].placed;
                    (What::Made(&by.binary, &by.instr.id.name, *n), number(&by.instr.id.layer))
                }
                None => (What::Outside(&o.value.base, &o.value.suffix), number(&o.value.layer)),
            });
            Line { step, round: number(&i.id.layer), reads: reads.collect(), rest: nameless(i) }
        });
        Fold { lines: lines.collect(), makers }
    }

    /// All lines in their order.
    pub fn parts(&self) -> Vec<Block> {
        let at: HashMap<_, usize> = self.lines.iter().enumerate().map(|(k, l)| ((&l.step.section, &l.step.placed.binary, &l.step.placed.instr.id), k)).collect();
        let next = |k: usize| {
            // what the lines inside of a loop read is not compared
            let l = Some(&self.lines[k]).filter(|l| l.rest.bodies.is_empty())?;
            let id = InstrId { layer: Some(Layer::Number(l.round? + 1)), ..l.step.placed.instr.id.clone() };
            at.get(&(&l.step.section, &l.step.placed.binary, &id)).copied().filter(|n| *n > k)
        };
        let (mut out, mut k) = (vec![], 0);
        while k < self.lines.len() {
            let lines = next(k).map_or(1, |n| n - k);
            let times = next(k).map_or(1, |_| self.times(k, lines));
            let part = if times > 1 { Block { start: k, lines, times } } else { Block { start: k, lines: 1, times: 1 } };
            k += part.lines * part.times;
            out.push(part);
        }
        out
    }

    /// How often `n` lines from `start` on are repeated.
    fn times(&self, start: usize, n: usize) -> usize {
        let round = self.lines[start].round;
        if self.lines[start..start + n].iter().any(|l| l.round != round || !l.rest.bodies.is_empty()) {
            return 1;
        }
        let mut times = 1;
        while start + (times + 1) * n <= self.lines.len() {
            let now = times;
            let pairs = |a: usize| (0..n).map(move |j| (&self.lines[start + a * n + j], &self.lines[start + now * n + j]));
            let same = pairs(0).all(|(a, b)| {
                let (s, t) = (a.step, b.step);
                b.round == round.map(|r| r + times) && (&s.section, &s.placed.binary, &s.placed.instr.id.name, s.receives) == (&t.section, &t.placed.binary, &t.placed.instr.id.name, t.receives) && a.rest == b.rest
            });
            // the first round can read something else; with two others, it is clear if a number stays or grows with the round
            let reads = |(a, b): (&Line, &Line)| a.reads.iter().zip(&b.reads).all(|(x, y)| x.0 == y.0 && (x.1 == y.1 || shift(x.1, a.round) == shift(y.1, b.round)));
            if !same || (1..times.min(3)).any(|a| !pairs(a).all(reads)) {
                break;
            }
            times += 1;
            // the last round can make something else
            if !pairs(0).all(|(a, b)| a.makes() == b.makes()) {
                break;
            }
        }
        times
    }

    /// The number of the first round, if it is one of several.
    pub fn round(&self, p: &Block) -> Option<usize> {
        self.lines[p.start].round.filter(|_| p.times > 1)
    }

    /// The names of the lines that made what line number `k` reads. Within the rounds of `p`, as all but the first one have them.
    pub fn from(&self, p: &Block, k: usize) -> Vec<String> {
        let made = |k: usize| self.lines[k].step.reads().into_iter().filter_map(|v| self.makers.get(v)).map(|(m, _)| &self.lines[*m].step.placed.instr.id).collect::<Vec<_>>();
        self.relative(p, k, made, |id| &id.layer, |id, at| format!("{}{at}", id.name))
    }

    fn reads(&self, p: &Block, k: usize) -> Vec<String> {
        self.relative(p, k, |k| self.lines[k].step.reads(), |v| &v.layer, named)
    }

    /// Names in line number `k` of the first round, with the distance from the round. One that is the same in several rounds stays as it is.
    fn relative<T: PartialEq + 'a>(&self, p: &Block, k: usize, all: impl Fn(usize) -> Vec<&'a T>, layer: impl Fn(&T) -> &Option<Layer>, show: impl Fn(&T, &str) -> String) -> Vec<String> {
        if p.times == 1 {
            return all(k).into_iter().map(|x| show(x, &at(layer(x), None))).collect();
        }
        let (now, other) = p.others(k);
        let round = self.lines[now].round;
        all(now).into_iter().zip(all(other)).map(|(x, y)| show(x, &at(layer(x), round.filter(|_| x != y)))).collect()
    }

    /// What the lines of the first round read in the place of what the others do: (line, value in the first round, value in the others).
    fn first(&self, p: &Block) -> Vec<(usize, String, String)> {
        let line = |k: usize| {
            let (now, other) = p.others(k);
            let (a, b, c) = (&self.lines[k], &self.lines[now], &self.lines[other]);
            let differ = a.reads.iter().zip(&b.reads).zip(&c.reads).map(|((x, y), z)| {
                let stays = y.1 == z.1;
                x.0 != y.0 || if stays { x.1 != y.1 } else { shift(x.1, a.round) != shift(y.1, b.round) }
            });
            let now = a.step.reads().into_iter().map(|v| value(v, None));
            // what only the sender of a message reads is not here
            now.zip(self.reads(p, k)).zip(differ).filter(|(_, d)| *d).map(move |((now, later), _)| (k, now, later)).collect::<Vec<_>>()
        };
        if p.times == 1 { vec![] } else { (p.start..p.start + p.lines).flat_map(line).collect() }
    }

    /// The values that the last round makes under another name: (line of the first round, value).
    fn last(&self, p: &Block) -> Vec<(usize, String)> {
        let line = |k: usize| {
            let (a, b) = (&self.lines[k], &self.lines[k + (p.times - 1) * p.lines]);
            let differ = a.makes() != b.makes();
            b.step.placed.instr.outs().filter(move |_| differ).map(move |o| (k, value(&o.name, None))).collect::<Vec<_>>()
        };
        (p.start..p.start + p.lines).flat_map(line).collect()
    }

    /// What is different in the first and in the last round.
    pub fn others(&self, p: &Block, k: usize) -> Vec<String> {
        let first = self.first(p).into_iter().filter(|x| x.0 == k).map(|(_, now, later)| format!("reads {now} the first time, then {later}"));
        first.chain(self.last(p).into_iter().filter(|x| x.0 == k).map(|(_, v)| format!("makes {v} the last time"))).collect()
    }
}

/// How far a number is from that of the round.
fn shift(n: Option<usize>, round: Option<usize>) -> Option<isize> {
    Some(n? as isize - round? as isize)
}

fn nameless(i: &Instr) -> Instr {
    let none = ValueName { base: i.id.name.clone(), layer: None, suffix: vec![] };
    let mut i = Instr { id: InstrId { layer: None, ..i.id.clone() }, after: vec![], ..i.clone() };
    i.op.operands_mut().iter_mut().for_each(|o| o.value = none.clone());
    std::iter::once(&mut i.out).chain(&mut i.more).for_each(|o| o.name = none.clone());
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn program(lines: &str) -> DeviceProgram {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{lines}");
        DeviceProgram::parse("p", &moonlet_split::split(&text).unwrap()["p0.prog"]).unwrap()
    }

    const LOAD: &str = "  chip:ld1: load x ← ext → x : {h:4} f32 ^\n";

    fn silu(k: usize, from: &str, to: &str, after: &str) -> String {
        format!("  chip:e1@{k}: silu {from}[h] → {to} : {{h:4}} f32 ^  after(chip:{after})\n")
    }

    fn chain() -> String {
        [LOAD, &silu(0, "x", "y@0", "ld1"), &silu(1, "y@0", "y@1", "e1@0"), &silu(2, "y@1", "y@2", "e1@1")].concat()
    }

    fn shown(lines: &str) -> Vec<(usize, usize, usize)> {
        Fold::new(&program(lines)).parts().iter().map(|p| (p.start, p.lines, p.times)).collect()
    }

    #[test]
    fn the_first_round_reads_something_else() {
        let p = program(&format!("{}  return y@2\n", chain()));
        let f = Fold::new(&p);
        let parts = f.parts();
        assert_eq!(parts, [Block { start: 0, lines: 1, times: 1 }, Block { start: 1, lines: 1, times: 3 }]);
        assert_eq!((f.round(&parts[0]), f.round(&parts[1])), (None, Some(0)));
        assert_eq!(f.first(&parts[1]), [(1, "x".to_string(), "y@l-1".to_string())]);
        assert_eq!((f.from(&parts[1], 1), f.last(&parts[1])), (vec!["e1@l-1".to_string()], vec![]));
    }

    /// A result of a loop is made by its last round, under the name that it has outside.
    #[test]
    fn the_last_round_makes_something_else() {
        let p = program("  chip:ld1: load x ← ext → x : {h:4} f32 ^\n  chip:lp1: loop l:3 carry a@l=x → y : {h:4} f32 ^  after(chip:ld1)\n    chip:e1@l: silu a@l[h] → b@l : {h:4} f32 ^\n    yield b@l\n  return y\n");
        let f = Fold::new(&p);
        let parts = f.parts();
        assert_eq!((parts[1].times, f.last(&parts[1])), (3, vec![(1, "y".to_string())]));
    }

    #[test_case("ld1", "x" => vec![(0, 1, 1), (1, 1, 2), (3, 1, 1)]; "the third reads what is before all")]
    #[test_case("e1@1", "y@1" => vec![(0, 1, 1), (1, 1, 3)]; "all read the one before")]
    fn a_round_that_reads_something_else(after: &str, from: &str) -> Vec<(usize, usize, usize)> {
        shown(&format!("{LOAD}{}{}{}  return y@2\n", silu(0, "x", "y@0", "ld1"), silu(1, "y@0", "y@1", "e1@0"), silu(2, from, "y@2", after)))
    }

    #[test_case("@1", "h:4" => vec![(0, 1, 2)]; "equal")]
    #[test_case("@1", "g:4" => vec![(0, 1, 1), (1, 1, 1)]; "another axis")]
    #[test_case("@2", "h:4" => vec![(0, 1, 1), (1, 1, 1)]; "a number is missing")]
    fn lines_that_are_equal(at: &str, axis: &str) -> Vec<(usize, usize, usize)> {
        shown(&format!("  chip:ld1@0: load w@0 ← ext → w@0 : {{h:4}} f32 ^\n  chip:ld1{at}: load w{at} ← ext → w{at} : {{{axis}}} f32 ^\n  return w@0\n"))
    }

    /// The second and the third round read the same value, but the fourth one the value of the round before it.
    #[test]
    fn a_number_that_stays_and_then_grows() {
        let lines = [LOAD, &silu(0, "x", "y@0", "ld1"), &silu(1, "y@0", "y@1", "e1@0"), &silu(2, "y@0", "y@2", "e1@0"), &silu(3, "y@2", "y@3", "e1@2")].concat();
        assert_eq!(shown(&format!("{lines}  return y@3\n")), [(0, 1, 1), (1, 1, 3), (4, 1, 1)]);
    }

    /// Something from outside that has a number of its own is not that of the round.
    #[test]
    fn a_number_that_stays() {
        let line = |k: usize| format!("  chip:e1@{k}: silu w@7[h] → y@{k} : {{h:4}} f32 ^  after(chip:ld1)\n");
        let p = program(&format!("  chip:ld1: load w@7 ← ext → w@7 : {{h:4}} f32 ^\n{}{}{}  return y@2\n", line(0), line(1), line(2)));
        let f = Fold::new(&p);
        let part = f.parts()[1];
        assert_eq!((part.times, f.reads(&part, 1), f.first(&part)), (3, vec!["w@7".to_string()], vec![]));
    }

    #[test_case(&[5, 5, 5] => ""; "equal")]
    #[test_case(&[5, 4, 3] => "; host: the first time, later less"; "less")]
    #[test_case(&[5, 5, 6] => "; host: the first time, later more"; "more")]
    #[test_case(&[5, 4, 6] => "; host: the first time, later other"; "less and more")]
    fn bytes_in_later_rounds(held: &[u64]) -> String {
        Block { start: 0, lines: 1, times: held.len() }.changes(&["host".to_string()], |k| vec![held[k]])
    }
}
