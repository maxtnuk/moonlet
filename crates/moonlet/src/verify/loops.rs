//! Rules about loops (SPEC-PROVISIONAL 4). Provisional, like the syntax.
//!
//! The lines inside of a loop are checked once, whatever the number of rounds: no rule depends on which round it is. A loop has a
//! [`Checker`] of its own for them, which also knows the values around it. For the lines around it, a loop is one instruction that
//! reads whatever the lines inside read from outside ([`Instr::reads`]).

use crate::text::code::codes;
use super::results::repaired;
use super::{same_set, Checker, Marks, Rule, State, SystemFinding, SystemReport};
use crate::ops::Kind;
use crate::program::pieces::Changing;
use crate::types::{Axis, BinaryName, Body, Carry, Coord, Digit, FileAxis, Instr, InstrId, InstrRef, Layer, Name, OperandAxis, Rounds, Type, Value, ValueName};
use crate::program::lines::Lines;
use crate::program::parts::Part;
use crate::system::Placed;
use crate::text::counted::counted;
use std::collections::{HashMap, HashSet};

pub(super) struct Inside<'a> {
    body: &'a Body,
    /// The owner of the results of the loop.
    owner: &'a [Coord],
    /// This loop and those around it, the outermost first.
    loops: Vec<&'a Rounds>,
    /// Which values around the loop, or carried by it, are other ones in every round.
    changing: Changing<'a>,
    /// Made around the loop, or carried by it.
    values: HashMap<&'a ValueName, Given<'a>>,
    /// The instructions around the loop.
    pub(super) ids: HashSet<(&'a BinaryName, &'a InstrId)>,
}

#[derive(Clone, Copy)]
pub(super) struct Given<'a> {
    pub(super) ty: &'a Type,
    /// `None` for what a loop carries.
    pub(super) maker: Option<&'a Instr>,
}

impl<'a> Checker<'a> {
    /// A value that was made around the loop, or that the loop carries.
    pub(super) fn around(&self, v: &ValueName) -> Option<Given<'a>> {
        self.inside.as_ref()?.values.get(v).copied()
    }

    /// Nothing if the lines are not in a loop.
    pub(super) fn yields(&self) -> &'a [ValueName] {
        self.inside.as_ref().map_or(&[], |n| &n.body.yields)
    }

    /// LP6: why an `after` leaves its block, if it does.
    pub(super) fn crosses(&self, r: &InstrRef) -> Option<(String, String)> {
        if r.section.is_none() && self.by_id.contains_key(&(&r.binary, &r.id)) {
            return None;
        }
        if self.inside.as_ref().is_some_and(|n| r.section.is_some() || n.ids.contains(&(&r.binary, &r.id))) {
            return Some((format!("`{r}` is outside of the loop, and only the loop itself can wait for it"), format!("write `{r}` in the `after` of the loop, not here")));
        }
        let here = |p: &Placed| r.section.is_none() && p.binary == r.binary && p.instr.id == r.id;
        let of = self.all.iter().find(|p| p.instr.bodies.iter().flat_map(|b| &b.lines).any(here))?;
        Some((format!("`{r}` is inside of a loop, and lines outside can only wait for the whole loop"), format!("write `{}:{}` in place of `{r}`", of.binary, of.instr.id)))
    }

    /// LP2: `true` if `v` is made inside of a loop that instruction `i` is not in. If so, this is reported here.
    pub(super) fn hidden(&mut self, i: usize, v: &ValueName) -> bool {
        if self.stray(&v.layer).is_some() {
            return true; // `scopes` says so
        }
        let has = |p: &&&Placed| {
            let carried = matches!(p.instr.op.kind(), Kind::Loop { carry, .. } if carry.iter().any(|c| c.name == *v));
            carried || p.instr.bodies.iter().flat_map(|b| &b.lines).any(|p| p.instr.outs().any(|o| o.name == *v))
        };
        let Some(of) = self.all.iter().find(has).map(|p| p.instr.id.clone()) else { return false };
        self.bad_with(i, Rule::LP2, format!("`{v}` is there only inside of the loop `{of}`"), "make it a result of the loop: `yield` it, and read the result".to_string());
        true
    }

    /// A loop that these lines are not in.
    fn stray<'b>(&self, layer: &'b Option<Layer>) -> Option<&'b Name> {
        match layer {
            Some(Layer::Loop(l)) if self.inside.as_ref().is_none_or(|n| n.loops.iter().all(|r| r.name != *l)) => Some(l),
            _ => None,
        }
    }

    /// LP2 · LP5.
    pub(super) fn scopes(&mut self) {
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            let layers = std::iter::once(&ins.id.layer).chain(ins.outs().map(|o| &o.name.layer)).chain(ins.op.inputs().into_iter().map(|v| &v.layer));
            if let Some(l) = layers.filter_map(|l| self.stray(l)).next() {
                self.bad(i, Rule::LP2, format!("`@{l}` is the round of a loop `{l}`, but this line is not inside of one"));
            }
            if let Kind::Load { source, file, .. } = ins.op.kind() && !file.is_empty() {
                if let Some(l) = self.stray(&source.layer) {
                    self.bad(i, Rule::LP2, format!("`@{l}` is the round of a loop `{l}`, but this line is not inside of one"));
                }
                let of = |a: &'a FileAxis| if let FileAxis::One { at: Layer::Loop(l), .. } = a { Some((a, l)) } else { None };
                let strays: Vec<_> = file.iter().filter_map(of).filter(|(_, l)| self.round(l).is_none()).collect();
                for (a, l) in strays {
                    self.bad(i, Rule::LP2, format!("`{a}` is the entry of a round of a loop `{l}`, but this line is not inside of one"));
                }
            }
            let Some(owner) = self.inside.as_ref().map(|n| n.owner) else { continue };
            if let Some(o) = ins.outs().find(|o| !same_set(&o.ty.owner, owner)) {
                let whole = if owner.is_empty() { "all devices".to_string() } else { codes(owner.iter().map(|c| format!("@{c}"))) };
                self.bad(i, Rule::LP5, format!("everything inside of a loop must be on the devices of its result, {whole}: `{} : {}`", o.name, o.ty));
            }
            if matches!(ins.op.kind(), Kind::Send { .. } | Kind::Move { .. }) {
                self.bad(i, Rule::LP5, format!("the same devices do every round of a loop, so there can be no `{}` inside of it", ins.op.mnemonic()));
            }
        }
    }

    /// LP1 · LP3 · LP4 · LP8, and all rules for the lines inside of instruction `i`.
    pub(super) fn bodies(&mut self, i: usize, marks: &mut Marks<'a>) {
        let ins = &self.all[i].instr;
        let (rounds, carry, body) = match (ins.op.kind(), &ins.bodies[..]) {
            (Kind::Loop { rounds, carry }, [body]) => (rounds, carry, body),
            (Kind::Loop { .. }, _) => return self.bad(i, Rule::F1, "a loop must have the lines of one round".to_string()),
            (_, []) => return,
            _ => return self.bad(i, Rule::F1, format!("only a loop can have lines inside of it, not `{}`", ins.op.mnemonic())),
        };
        let mut loops = self.inside.as_ref().map_or(vec![], |n| n.loops.clone());
        let name = &rounds.name;
        self.rounds_fit(i, rounds, body, &loops);
        loops.push(rounds);

        let mut values = self.inside.as_ref().map_or(HashMap::new(), |n| n.values.clone());
        for (v, m) in &self.makers {
            values.extend(self.made(v).map(|ty| (*v, Given { ty, maker: Some(&self.all[m[0]].instr) })));
        }
        self.carried_fit(i, carry, body, &mut values);

        let mut ids = self.inside.as_ref().map_or(HashSet::new(), |n| n.ids.clone());
        ids.extend(self.by_id.keys());
        let mut changing = self.changing();
        carry.iter().for_each(|c| changing.carry(c, name));
        let mut inner = Checker {
            topology: self.topology,
            part: Part { returns: &[], ..self.part },
            levels: self.levels,
            added: self.added,
            sent: HashSet::new(),
            all: vec![],
            lines: vec![],
            first: self.lines[i] + 1,
            inside: Some(Inside { body, owner: &ins.out.ty.owner, loops, values, ids, changing }),
            by_id: HashMap::new(),
            makers: HashMap::new(),
            readers: HashMap::new(),
            wires: self.wires.clone(),
            report: SystemReport::default(),
        }
        .with(&body.lines, Lines::in_block(self.all[i].binary.as_str(), &body.lines), self.lines[i] + 1);
        inner.check(marks);
        inner.rounds();
        inner.yields_fit(self.lines[i] + ins.height() - 1, name, carry.len(), ins, &self.with_line(i));
        self.report.violations.extend(inner.report.violations);
        self.report.notes.extend(inner.report.notes);
    }

    /// LP1 · LP3 · LP8. `around` are the loops that this one is in.
    fn rounds_fit(&mut self, i: usize, rounds: &Rounds, body: &Body, around: &[&Rounds]) {
        let name = &rounds.name;
        if name.as_str().bytes().all(|b| b.is_ascii_digit()) {
            self.bad(i, Rule::LP1, format!("the name of a loop must not be a number, because `@{name}` is then a layer"));
        }
        if self.levels.level(name).is_some() || self.topology.memory(name).is_some() || around.iter().any(|r| r.name == *name) {
            self.bad(i, Rule::LP1, format!("the name of a loop must differ from those of levels, of memories and of the loops around it: `{name}`"));
        }
        if rounds.count == 0 {
            self.bad(i, Rule::LP1, "a loop must have at least one round".to_string());
        }
        if rounds.ahead > 0 {
            let why = if !body.makes_pieces(name) {
                Some("a loop over layers is written out, and then its lines overlap without it".to_string())
            } else if self.all[i].communicates().is_empty() {
                Some("nothing in this loop communicates, so there is nothing to hide".to_string())
            } else if rounds.ahead >= rounds.count {
                Some(format!("after the first one, the loop has only {}", counted(rounds.count.saturating_sub(1), "round")))
            } else {
                None
            };
            why.into_iter().for_each(|why| self.bad(i, Rule::LP8, format!("`ahead={}` is not possible: {why}", rounds.ahead)));
        }
        if rounds.first != 0 && body.makes_pieces(name) {
            self.bad(i, Rule::LP3, format!("a loop that goes through pieces must begin at 0, because no type can say that only some pieces are there: `{rounds}`"));
        }
    }

    /// LP4 and F4: what a loop carries, which is added to the `values` that its lines can read.
    fn carried_fit(&mut self, i: usize, carry: &'a [Carry], body: &Body, values: &mut HashMap<&'a ValueName, Given<'a>>) {
        let ins = &self.all[i].instr;
        if carry.len() > ins.outs().count() || ins.outs().count() != body.yields.len() {
            let (carries, yields, results) = (carry.len(), body.yields.len(), ins.outs().count());
            self.bad(i, Rule::LP4, format!("a loop must yield one value for each result, and have a result for each value that it carries: it carries {carries}, yields {yields} and has {}", counted(results, "result")));
        }
        for (k, (c, o)) in carry.iter().zip(ins.outs()).enumerate() {
            let ty = &o.ty;
            if values.insert(&c.name, Given { ty, maker: None }).is_some() {
                self.bad(i, Rule::F4, format!("value `{}` must be made once only, but a loop carries it, and there is another one", c.name));
            }
            // like the result of an instruction, it can be on fewer devices than what it comes from
            let Some(first) = self.made(&c.first) else { continue };
            if !first.agrees(ty) || !first.owner.iter().all(|x| ty.owner.contains(x)) {
                let detail = format!("what a loop carries must have one type from the first round to the result, but `{} : {first}` becomes `{} : {ty}`", c.first, o.name);
                // the lines inside agree with what comes in, so the result is what is wrong
                let inside = body.lines.iter().flat_map(|p| p.instr.outs()).find(|v| body.yields.get(k) == Some(&v.name));
                let fits = inside.is_some_and(|v| v.ty.agrees(first) && v.ty.owner == first.owner);
                // `first` can be without a mark itself
                match repaired(&self.levels.digits(), &State::of(first), first).filter(|_| fits) {
                    Some(right) => self.bad_with(i, Rule::LP4, detail, format!("write `{} : {right}`", o.name)),
                    None => self.bad(i, Rule::LP4, detail),
                }
            }
        }
    }

    /// LP2 · LP3 · LP4 · F7: what the lines of `ins` yield, on this line of the text. The first `carried` go to the next round.
    fn yields_fit(&mut self, line: usize, name: &Name, carried: usize, ins: &Instr, of: &str) {
        let Some(body) = ins.bodies.first() else { return };
        for (k, (v, o)) in body.yields.iter().zip(ins.outs()).enumerate() {
            match self.made(v) {
                None if self.stray(&v.layer).is_some() => self.bad_line(line, Rule::LP2, format!("`{v}` belongs to another loop")),
                None => self.bad_line(line, Rule::F7, format!("no instruction makes `{v}`, which is yielded here")),
                Some(ty) if k >= carried => self.joined(line, name, v, ty, o, of),
                Some(ty) if !ty.agrees(&o.ty) || !same_set(&ty.owner, &o.ty.owner) => {
                    self.bad_line(line, Rule::LP4, format!("what a loop yields must have the type of its result, but `{v} : {ty}` becomes `{} : {}`", o.name, o.ty));
                }
                Some(_) => {}
            }
        }
    }

    /// LP3: what becomes of a value that every round yields and none carries on.
    fn joined(&mut self, line: usize, name: &Name, v: &ValueName, ty: &Type, o: &Value, of: &str) {
        let mut want = State::of(ty);
        let digit = |d: &Digit| d.level == *name;
        let split: Vec<usize> = (0..want.axes.len()).filter(|k| want.axes[*k].split.iter().any(digit)).collect();
        let added = want.partial.iter().any(digit);
        if split.is_empty() && !added {
            let help = "to keep it, carry it from round to round; if it is the same in all of them, make it outside of the loop";
            return self.help_line(line, Rule::LP3, format!("the rounds of `{name}` make neither pieces of `{v}` (`/{name}`) nor parts of a sum (`+{name}`), so only the last one would remain: `{ty}`"), help.to_string());
        }
        for k in split {
            let a = &mut want.axes[k];
            if !a.split.last().is_some_and(digit) {
                let detail = format!("the rounds of `{name}` put the pieces of `{}` together one after the other, so `/{name}` must be the last digit, found `{a}`", a.name);
                return self.help_line(line, Rule::LP3, detail, "gather over the others first".to_string());
            }
            a.split.pop();
        }
        want.partial.retain(|d| !digit(d));
        let got = State::of(&o.ty);
        let sizes = want.axes.iter().map(|x| x.size).eq(got.axes.iter().map(|x| x.size));
        if !want.same_shape(&got) || !sizes || ty.elem != o.ty.elem || !same_set(&want.owner, &got.owner) {
            let detail = format!("the rounds of `{name}` make `{want}` of `{v}`, but the loop says `{} : {}`", o.name, o.ty);
            // the owner of a result is not always that of what is yielded
            let right = repaired(&self.levels.digits(), &want, &o.ty).filter(|_| same_set(&want.owner, &got.owner));
            let help = right.map(|right| format!("in `{of}`, write `{} : {right}`", o.name));
            self.report.violations.push(SystemFinding { rule: Rule::LP3, line, at: None, detail, help });
        } else if ty.memory != o.ty.memory {
            self.help_line(line, Rule::LP3, format!("the result `{}` must be in the memory of `{v}`, which is yielded, but `{v} : {ty}` becomes `{} : {}`", o.name, o.name, o.ty), "copy it inside of the loop, or after it".to_string());
        }
    }

    /// Which values here are other ones in every round of a loop.
    fn changing(&self) -> Changing<'a> {
        let mut all = self.inside.as_ref().map_or(Changing::default(), |n| n.changing.clone());
        // the lines are those of the body, or of the program
        let loops: Vec<&Name> = self.inside.iter().flat_map(|n| &n.loops).map(|r| &r.name).collect();
        all.follow(self.inside.as_ref().map_or(&self.part.program.instrs, |n| &n.body.lines), &loops);
        all
    }

    /// LP7: what the rounds of a loop take pieces of is the same value in all of them.
    fn rounds(&mut self) {
        let loops = self.inside.as_ref().map_or(vec![], |n| n.loops.clone());
        if !self.all.iter().any(|p| p.instr.digits().any(|d| loops.iter().any(|r| r.name == d.level))) {
            return;
        }
        let known = self.changing();
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            // the lines of a loop are looked at by themselves
            for (v, by) in ins.cuts(|v| self.made(v)) {
                let new = |n: &Name| match ins.op.kind() {
                    // the result has the name of the input, which is not a value of the program
                    Kind::Load { .. } => ins.rounds_loaded().any(|l| l == n),
                    _ => known.has(v, n),
                };
                let Some(n) = by.iter().map(|d| &d.level).find(|n| new(n)) else { continue };
                self.bad_with(i, Rule::LP7, format!("every round of `{n}` takes another piece of `{v}`, but `{v}` is another value in every one of them, so these would not be the pieces of one value"), format!("read `{v}` whole, or cut a value that stays the same"));
            }
        }
    }

    /// `None` if the lines are not inside of this loop.
    pub(super) fn round(&self, name: &Name) -> Option<&'a Rounds> {
        self.inside.as_ref()?.loops.iter().find(|r| r.name == *name).copied()
    }

    /// Of a level, or of a loop that the lines are in.
    pub(super) fn count(&self, d: &Digit) -> Option<usize> {
        match self.round(&d.level) {
            Some(r) => d.part.is_none().then_some(r.count),
            None => self.levels.count(d),
        }
    }

    /// `None` if a count is not known or the product is too large.
    pub(super) fn product(&self, ds: &[Digit]) -> Option<usize> {
        ds.iter().try_fold(1usize, |n, d| n.checked_mul(self.count(d)?))
    }

    /// For an axis that is split already and read in still smaller pieces, one in each round. A device has all of them, so it needs no other one
    /// for that.
    pub(super) fn cut_by_rounds(&self, made: &Axis, read: &OperandAxis) -> bool {
        let more = read.split.strip_prefix(&made.split[..]);
        more.is_some_and(|m| !m.is_empty() && m.iter().all(|d| self.round(&d.level).is_some()))
    }
}

#[cfg(test)]
mod tests {
    use crate::System;
    use test_case::test_case;

    /// Two loops, and a line that waits for them and for `also`.
    #[test_case("chip:e1@l" => "`chip:e1@l` is inside of a loop, and lines outside can only wait for the whole loop / write `chip:lp1` in place of `chip:e1@l`"; "a line of the first loop")]
    #[test_case("chip:e2@m" => "`chip:e2@m` is inside of a loop, and lines outside can only wait for the whole loop / write `chip:lp2` in place of `chip:e2@m`"; "a line of the second loop")]
    #[test_case("nvswitch:e2@m" => "nothing about loops"; "a line of another binary")]
    #[test_case("chip:e9@m" => "nothing about loops"; "a line that is not there")]
    fn waiting_for(also: &str) -> String {
        let ty = "{t:4} f64 ^";
        let text = format!(
            "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {ty}
  chip:lp1: loop l:2 carry h=x → y : {ty}  after(chip:ld1)
    chip:e1@l: silu h[t] → b@l : {ty}
    yield b@l
  chip:lp2: loop m:2 carry g=x → z : {ty}  after(chip:ld1)
    chip:e2@m: silu g[t] → d@m : {ty}
    yield d@m
  chip:e3: add y[t], z[t] → w : {ty}  after(chip:lp1, chip:lp2, {also})
  return w
"
        );
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
        assert!(!r.violations.is_empty());
        let about = r.violations.iter().find(|v| v.detail.contains("loop"));
        about.map_or("nothing about loops".to_string(), |v| format!("{} / {}", v.detail, v.help.as_deref().unwrap_or_default()))
    }
}
