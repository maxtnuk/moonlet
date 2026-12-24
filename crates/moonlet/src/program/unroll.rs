//! Writes loops out: every round as lines of its own, which every tool can read. **Provisional**, like loops (SPEC 1.7).
//!
//! - `@l` becomes the number of the round, and a carried value the one that it is in that round.
//! - The value that the last round yields gets the name of the result, so the lines after the loop stay as they are.
//! - A line of the body also waits for what it reads from outside, because the loop no longer does that for it. That one round
//!   starts after another is not kept, only what it reads from the other; there is nothing else to tell them apart.
//!
//! A loop that goes through pieces ([`crate::Digit`]) has no such form, because no instruction cuts and joins them.
//! [`SystemFile::unroll_layers`] leaves it as it is, with everything inside of it, and writes out the loops around it.
//!
//! ```
//! let text = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {h:4} f64 ^
//!   chip:lp1: loop l:2 carry a=x → y : {h:4} f64 ^  after(chip:ld1)
//!     chip:e1@l: silu a[h] → b@l : {h:4} f64 ^
//!     yield b@l
//!   return y
//! ";
//! let out = moonlet::System::parse("x", text).unwrap().unroll().unwrap().to_string();
//! assert!(out.ends_with("\
//!   chip:e1@0: silu x[h] → b@0 : {h:4} f64 ^  after(chip:ld1)
//!   chip:e1@1: silu b@0[h] → y : {h:4} f64 ^  after(chip:e1@0)
//!   return y
//! "));
//! ```

use crate::error::UnrollError;
use crate::ops::{Attr, Kind};
use crate::sections::{Section, SystemFile};
use super::lines;
use crate::system::{Placed, Program, System};
use crate::types::{Carry, FileAxis, Instr, InstrId, InstrRef, Name, Rounds, ValueName};
use std::collections::{HashMap, HashSet};

/// More lines than this are most likely a mistake in the number of rounds.
const MOST: usize = 100_000;

impl System {
    /// The same program without loops. It must have no violations.
    pub fn unroll(self) -> Result<System, UnrollError> {
        let device = self.topology.device.clone();
        let (program, top) = self.program.without_loops(device.as_str(), false)?;
        Ok(System { ops: self.ops, ..System::new(self.topology, program, top.all(&self.returns)?) })
    }
}

impl SystemFile {
    /// Whether there are loops in it.
    pub fn has_loops(&self) -> bool {
        self.sections.iter().flat_map(|s| &s.program.instrs).any(|p| matches!(p.instr.op.kind(), Kind::Loop { .. }))
    }

    /// Whether there are loops that [`SystemFile::unroll_layers`] writes out.
    pub fn has_layers(&self) -> bool {
        self.sections.iter().flat_map(|s| &s.program.instrs).any(|p| matches!(p.instr.op.kind(), Kind::Loop { .. }) && !p.instr.makes_pieces())
    }

    /// The same programs without loops. They must have no violations.
    pub fn unroll(self) -> Result<SystemFile, UnrollError> {
        self.written(false)
    }

    /// The same programs, in which only those loops are left whose rounds make pieces of a value or parts of a sum, and what is inside of
    /// them. They must have no violations.
    pub fn unroll_layers(self) -> Result<SystemFile, UnrollError> {
        self.written(true)
    }

    fn written(self, keep: bool) -> Result<SystemFile, UnrollError> {
        let (mut sections, mut tops) = (vec![], vec![]);
        for s in self.sections {
            let device = s.head.as_ref().map_or(&self.topology.device, |h| &h.on.kind).clone();
            let (program, top) = s.program.without_loops(device.as_str(), keep)?;
            sections.push(Section { returns: top.all(&s.returns)?, program, head: s.head });
            tops.push(top);
        }
        // a program can get what a loop of another one gives
        let of: HashMap<Name, &Lines> = sections.iter().zip(&tops).filter_map(|(s, t)| Some((s.name()?.clone(), t))).collect();
        for i in sections.iter_mut().flat_map(|s| &mut s.program.instrs).map(|p| &mut p.instr) {
            let Kind::Move { x, from } = i.op.kind() else { continue };
            let Some(top) = of.get(from) else { continue };
            let (from, x) = (from.clone(), top.read(x));
            let mut after = vec![];
            for r in std::mem::take(&mut i.after) {
                let there = InstrRef { section: None, ..r.clone() };
                match top.loops.get(&there).filter(|_| r.section.as_ref() == Some(&from)) {
                    Some(_) => top.makers.get(&x).into_iter().for_each(|m| add(&mut after, InstrRef { section: Some(from.clone()), ..m.clone() })),
                    None => add(&mut after, r),
                }
            }
            i.after = after;
            i.op.operands_mut()[0].value = x;
        }
        Ok(SystemFile { ops: self.ops, ..SystemFile::new(self.topology, sections) })
    }
}

/// A program without loops over layers, as [`Program::flat`] gives it.
pub(crate) struct Flat<'a> {
    /// In canonical order, each with the line that it comes from.
    pub(crate) lines: Vec<(Origin<'a>, Placed)>,
    pub(crate) returns: Vec<ValueName>,
}

impl Program {
    /// The program without its loops, and what became of the values and loops outside of any loop. See [`Lines::keep`].
    fn without_loops(self, leaf: &str, keep: bool) -> Result<(Program, Lines), UnrollError> {
        let mut top = Lines { keep, ..Lines::default() };
        if self.instrs.iter().all(|p| p.instr.bodies.is_empty()) {
            return Ok((self, top));
        }
        let out = top.written_out(leaf, &self)?.into_iter().map(|(_, p)| p).collect();
        Ok((Program { splits: self.splits, instrs: out }, top))
    }

    /// What [`SystemFile::unroll_layers`] makes, for a tool that has to say where in the text something is.
    pub(crate) fn flat(&self, leaf: &str, returns: &[ValueName]) -> Result<Flat<'_>, UnrollError> {
        let mut top = Lines { keep: true, ..Lines::default() };
        let (at, all): (Vec<Origin>, Vec<Placed>) = top.written_out(leaf, self)?.into_iter().unzip();
        let order = lines::Lines::in_block(leaf, &all);
        let mut all: Vec<Option<Placed>> = all.into_iter().map(Some).collect();
        let lines = order.into_iter().filter_map(|i| Some((at[i], all[i].take()?))).collect();
        Ok(Flat { lines, returns: top.all(returns)? })
    }
}

fn add(to: &mut Vec<InstrRef>, r: InstrRef) {
    if !to.contains(&r) {
        to.push(r);
    }
}

/// The line of the text that an instruction comes from.
#[derive(Clone, Copy)]
pub(crate) struct Origin<'a> {
    /// Counted from 0 at the first instruction.
    pub(crate) line: usize,
    pub(crate) of: &'a Placed,
}

/// What the names mean in lines that stand together: those of a program, or of one round of a loop.
#[derive(Clone, Default)]
struct Lines {
    /// The numbers of the rounds that they are in.
    rounds: HashMap<Name, usize>,
    /// The names that values of the last round get.
    renamed: HashMap<ValueName, ValueName>,
    /// Which value a carried one is, and a result that no line makes under its own name.
    values: HashMap<ValueName, ValueName>,
    /// What makes every value written so far, by its new name.
    makers: HashMap<ValueName, InstrRef>,
    /// The loops among these lines, by their old names, and the values that they give.
    loops: HashMap<InstrRef, Vec<ValueName>>,
    /// Whether they are inside of a loop.
    inside: bool,
    /// Whether loops that make pieces stay.
    keep: bool,
}

impl Lines {
    /// The number of the round of the loop `name`, if they are in one.
    fn number(&self, name: &Name) -> Option<usize> {
        self.rounds.get(name).copied()
    }

    /// The name of a value where it is made.
    fn made(&self, v: &ValueName) -> ValueName {
        self.renamed.get(v).cloned().unwrap_or_else(|| v.in_rounds(|name| self.number(name)))
    }

    /// The name of a value where it is read.
    fn read(&self, v: &ValueName) -> ValueName {
        self.values.get(v).cloned().unwrap_or_else(|| self.made(v))
    }

    /// The names of the values that a program returns. Two results of a loop can be one value of its last round.
    fn all(&self, returns: &[ValueName]) -> Result<Vec<ValueName>, UnrollError> {
        let all: Vec<_> = returns.iter().map(|v| self.read(v)).collect();
        for (k, v) in all.iter().enumerate() {
            if let Some(first) = all[..k].iter().position(|w| w == v).filter(|i| returns[*i] != returns[k]) {
                return Err(UnrollError::Returned { first: Box::new(returns[first].clone()), second: Box::new(returns[k].clone()) });
            }
        }
        Ok(all)
    }

    fn id(&self, id: &InstrId) -> InstrId {
        InstrId { layer: id.layer.as_ref().map(|l| l.in_rounds(|name| self.number(name))), ..id.clone() }
    }

    /// All lines of a program, after checking that their names differ.
    fn written_out<'a>(&mut self, leaf: &str, p: &'a Program) -> Result<Vec<(Origin<'a>, Placed)>, UnrollError> {
        let mut out = vec![];
        self.write(leaf, &p.instrs, 0, &mut out)?;
        let (mut ids, mut values) = (HashSet::new(), HashSet::new());
        for (_, p) in &out {
            if !ids.insert((&p.binary, &p.instr.id)) {
                return Err(UnrollError::Line { line: Box::new(p.at()) });
            }
            if let Some(o) = p.instr.outs().find(|o| !values.insert(&o.name)) {
                return Err(UnrollError::Value { value: Box::new(o.name.clone()) });
            }
        }
        Ok(out)
    }

    /// These lines, of which the first is line `at` of the text.
    fn write<'a>(&mut self, leaf: &str, lines: &'a [Placed], mut at: usize, out: &mut Vec<(Origin<'a>, Placed)>) -> Result<(), UnrollError> {
        let own: HashSet<&ValueName> = lines.iter().flat_map(|p| p.instr.outs()).map(|o| &o.name).collect();
        // in this order, what is read is there
        for p in lines::Lines::in_block(leaf, lines).into_iter().map(|i| &lines[i]) {
            let here = at;
            at += p.instr.height();
            if let Kind::Loop { rounds, carry } = p.instr.op.kind() && !(self.keep && p.instr.makes_pieces()) {
                self.rounds_of(p, rounds, carry, here + 1, out)?;
                continue;
            }
            let mut new = p.clone();
            self.rename(&mut new.instr);
            new.instr.after = self.after(&p.instr, &own);
            for o in new.instr.outs() {
                self.makers.insert(o.name.clone(), new.at());
            }
            if out.len() >= MOST {
                return Err(UnrollError::TooLong { most: MOST });
            }
            out.push((Origin { line: here, of: p }, new));
        }
        Ok(())
    }

    /// The names in a line that is written out, and in the lines inside of it.
    fn rename(&self, i: &mut Instr) {
        i.id = self.id(&i.id);
        i.op.operands_mut().iter_mut().for_each(|x| x.value = self.read(&x.value));
        for a in i.op.attrs_mut() {
            match a {
                Attr::Carry(all) => *all = all.iter().map(|c| Carry { name: self.made(&c.name), first: self.read(&c.first) }).collect(),
                Attr::File(axes) => axes.iter_mut().for_each(|x| if let FileAxis::One { at, .. } = x { *at = at.in_rounds(|name| self.number(name)) }),
                _ => {}
            }
        }
        std::iter::once(&mut i.out).chain(&mut i.more).for_each(|o| o.name = self.made(&o.name));
        for b in &mut i.bodies {
            for p in &mut b.lines {
                self.rename(&mut p.instr);
                p.instr.after.iter_mut().for_each(|r| r.id = self.id(&r.id));
            }
            b.yields.iter_mut().for_each(|v| *v = self.read(v));
        }
    }

    fn after(&self, i: &Instr, own: &HashSet<&ValueName>) -> Vec<InstrRef> {
        let reads = i.reads();
        let now: Vec<ValueName> = reads.iter().map(|v| self.read(v)).collect();
        let waits_for_loop = |r: &InstrRef| self.loops.contains_key(r);
        let mut all = vec![];
        for r in &i.after {
            let Some(given) = self.loops.get(r) else {
                add(&mut all, InstrRef { id: self.id(&r.id), ..r.clone() });
                continue;
            };
            // the results that this line reads, or all if it only waits
            let mut some: Vec<_> = given.iter().filter(|v| now.contains(v)).collect();
            if some.is_empty() {
                some = given.iter().collect();
            }
            some.into_iter().filter_map(|v| self.makers.get(v)).for_each(|m| add(&mut all, m.clone()));
        }
        if !self.inside && !i.after.iter().any(waits_for_loop) {
            return all;
        }
        // in the order in which the line reads, as the compiler writes them
        let mut sorted = vec![];
        for (v, now) in reads.into_iter().zip(&now) {
            if let Some(m) = self.makers.get(now).filter(|m| !own.contains(v) || all.contains(m)) {
                add(&mut sorted, m.clone());
            }
        }
        all.into_iter().for_each(|r| add(&mut sorted, r));
        sorted
    }

    /// All rounds of the loop `p`, whose body starts at line `first`.
    fn rounds_of<'a>(&mut self, p: &'a Placed, rounds: &Rounds, carry: &[Carry], first: usize, out: &mut Vec<(Origin<'a>, Placed)>) -> Result<(), UnrollError> {
        let [body] = &p.instr.bodies[..] else { return Err(UnrollError::Body { line: Box::new(p.at()) }) };
        if p.instr.makes_pieces() {
            return Err(UnrollError::Pieces { line: Box::new(p.at()) });
        }
        // to load a value under another name would read another input
        let loads = |p: &&Placed| matches!(p.instr.op.kind(), Kind::Load { .. });
        let own: HashSet<&ValueName> = body.lines.iter().filter(|p| !loads(p)).flat_map(|p| p.instr.outs()).map(|o| &o.name).collect();
        let mut now: Vec<ValueName> = carry.iter().map(|c| self.read(&c.first)).collect();
        for k in 0..rounds.count {
            let mut round = Lines { inside: true, loops: HashMap::new(), makers: std::mem::take(&mut self.makers), ..self.clone() };
            round.rounds.insert(rounds.name.clone(), rounds.first + k);
            round.values.extend(carry.iter().map(|c| c.name.clone()).zip(now));
            if k + 1 == rounds.count {
                for (y, o) in body.yields.iter().zip(p.instr.outs()).filter(|(y, _)| own.contains(y)) {
                    round.renamed.entry(y.clone()).or_insert_with(|| self.made(&o.name));
                }
            }
            round.write(p.binary.as_str(), &body.lines, first, out)?;
            now = body.yields.iter().map(|y| round.read(y)).collect();
            self.makers = round.makers;
        }
        for (o, v) in p.instr.outs().zip(&now) {
            self.values.insert(o.name.clone(), v.clone());
        }
        self.loops.insert(p.at(), now);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The entry that a round reads is a number then.
    #[test]
    fn entries_of_an_input() {
        let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:lp1: loop l:2..3 carry c=x → y : {h:4} f32 ^  after(chip:ld1)\n    chip:ld2@l: load w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^\n    chip:e1@l: mul c[h], w@l[h] → n@l : {h:4} f32 ^  after(chip:ld2@l)\n    yield n@l\n  return y\n";
        let text = text.replace("program\n", "program\n  chip:ld1: load x ← ext → x : {h:4} f32 ^\n");
        let flat = System::parse("t", &text).unwrap().unroll().unwrap();
        let loads: Vec<_> = flat.program.instrs.iter().map(|p| p.instr.to_string()).filter(|l| l.contains("load w")).collect();
        assert_eq!(loads, ["ld2@2: load w[layer:4=2, h] ← ext → w@2 : {h:4} f32 ^", "ld2@3: load w[layer:4=3, h] ← ext → w@3 : {h:4} f32 ^"]);
        assert!(flat.verify().unwrap().violations.is_empty());
    }

    const LOOP: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op twice x{*} → {*}

program
  chip:ld1: load x ← ext → x : {h:4} f64 ^
  chip:lp1: loop l:2 carry a=x → y : {h:4} f64 ^  after(chip:ld1)
    chip:e1@l: twice a[h] → b@l : {h:4} f64 ^
    yield b@l
  return y
";

    #[test]
    fn definitions_stay() {
        let file = SystemFile::parse("x", LOOP).unwrap();
        assert_eq!((file.ops.len(), &file.clone().unroll().unwrap().ops), (1, &file.ops));
        assert_eq!(System::parse("x", LOOP).unwrap().unroll().unwrap().ops, file.ops);
    }

    #[test]
    fn has_loops_until_they_are_written_out() {
        let file = SystemFile::parse("x", LOOP).unwrap();
        assert!(file.has_loops());
        assert!(file.has_layers() && !file.unroll().unwrap().has_loops());
    }

    /// What becomes of the names in `return`, for a loop that carries two values.
    #[test_case("b@l, a" => Ok("y, b@0".into()); "each has a line that makes it")]
    #[test_case("b@l, x" => Ok("y, x".into()); "one is what was there before")]
    #[test_case("b@l, b@l" => Err("without loops, the returned values y and z would be one value with one name; return only one of them".into()); "both are one value")]
    fn returned_values(yields: &str) -> Result<String, String> {
        let text = LOOP.replace("carry a=x → y : {h:4} f64 ^", "carry a=x, c=x → y : {h:4} f64 ^, z : {h:4} f64 ^").replace("yield b@l", &format!("yield {yields}")).replace("return y", "return y, z");
        let system = System::parse("x", &text).unwrap().unroll().map_err(|e| e.to_string())?;
        Ok(system.returns.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "))
    }

    /// `loop l:2` does the work of two layers, and the loop i inside of it goes through the pieces of its value.
    const PIECES: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:4} f64 ^
  chip:lp1: loop l:2 carry a=x → y : {h:4} f64 ^  after(chip:ld1)
    chip:ld2@l: load w@l ← ext → w@l : {h:4} f64 ^
    chip:lp2@l: loop i:2 carry s=a → t@l : {h:4} f64 ^, b@l : {h:4} f64 ^  after(chip:ld2@l)
      chip:e1@l: mul a[h/i], w@l[h/i] → p@l : {h:4/i} f64 ^chip
      chip:e2@l: silu s[h] → r : {h:4} f64 ^
      chip:e3: silu r[h] → q : {h:4} f64 ^  after(chip:e2@l)
      yield q, p@l
    yield b@l
  return y
";

    /// The second round reads what the first one makes, and waits for it, also where only the inner loop reads it.
    #[test]
    fn a_loop_over_pieces_stays() {
        let file = SystemFile::parse("x", PIECES).unwrap();
        assert!(file.has_layers());
        let out = file.clone().unroll_layers().unwrap();
        let text = out.to_string();
        assert!(text.ends_with("\
  chip:ld1: load x ← ext → x : {h:4} f64 ^
  chip:ld2@0: load w@0 ← ext → w@0 : {h:4} f64 ^
  chip:lp2@0: loop i:2 carry s=x → t@0 : {h:4} f64 ^, b@0 : {h:4} f64 ^  after(chip:ld1, chip:ld2@0)
    chip:e1@0: mul x[h/i], w@0[h/i] → p@0 : {h:4/i} f64 ^chip
    chip:e2@0: silu s[h] → r : {h:4} f64 ^
    chip:e3: silu r[h] → q : {h:4} f64 ^  after(chip:e2@0)
    yield q, p@0
  chip:ld2@1: load w@1 ← ext → w@1 : {h:4} f64 ^
  chip:lp2@1: loop i:2 carry s=b@0 → t@1 : {h:4} f64 ^, y : {h:4} f64 ^  after(chip:lp2@0, chip:ld2@1)
    chip:e1@1: mul b@0[h/i], w@1[h/i] → p@1 : {h:4/i} f64 ^chip
    chip:e2@1: silu s[h] → r : {h:4} f64 ^
    chip:e3: silu r[h] → q : {h:4} f64 ^  after(chip:e2@1)
    yield q, p@1
  return y
"), "{text}");
        assert!(out.has_loops() && !out.has_layers());
        // it can be read again, has no violations, and nothing is left to do
        let again = SystemFile::parse("x", &text).unwrap();
        assert_eq!(again.verify().unwrap().violations, []);
        assert_eq!(again.clone().unroll_layers().unwrap(), again);
        assert!(matches!(file.unroll(), Err(UnrollError::Pieces { .. })));
    }
}
