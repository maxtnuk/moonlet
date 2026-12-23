//! Rules about loops (SPEC 3.9). Provisional, like the syntax.
//!
//! The lines inside of a loop are checked once, whatever the number of rounds: no rule depends on which round it is. A loop has a
//! [`Checker`] of its own for them, which also knows the values around it. For the lines around it, a loop is one instruction that
//! reads whatever the lines inside read from outside ([`Instr::reads`]).

use super::{join, same_set, Checker, Marks, Rule, State, SystemReport};
use crate::ops::Kind;
use crate::types::{BinaryName, Body, Coord, Instr, InstrId, InstrRef, Layer, Name, Type, ValueName};
use crate::system::{in_block, Part, Placed};
use std::collections::{HashMap, HashSet};

/// What the lines inside of a loop know about the loop and what is around it.
pub(super) struct Inside<'a> {
    body: &'a Body,
    /// The owner of the results of the loop, which is that of everything inside.
    owner: &'a [Coord],
    /// The names of this loop and those around it.
    loops: Vec<&'a Name>,
    /// The values made around the loop, and those that it carries.
    values: HashMap<&'a ValueName, Given<'a>>,
    /// The instructions around it.
    pub(super) ids: HashSet<(&'a BinaryName, &'a InstrId)>,
}

#[derive(Clone, Copy)]
pub(super) struct Given<'a> {
    pub(super) ty: &'a Type,
    /// `None` for what a loop carries.
    pub(super) maker: Option<&'a Instr>,
}

impl<'a> Checker<'a> {
    /// A value from outside of the loop, or one that it carries.
    pub(super) fn around(&self, v: &ValueName) -> Option<Given<'a>> {
        self.inside.as_ref()?.values.get(v).copied()
    }

    /// What the lines yield. Nothing if they are not in a loop.
    pub(super) fn yields(&self) -> &'a [ValueName] {
        self.inside.as_ref().map_or(&[], |n| &n.body.yields)
    }

    /// LP6: why an `after` leaves its block, if it does.
    pub(super) fn crosses(&self, r: &InstrRef) -> Option<String> {
        if r.section.is_none() && self.by_id.contains_key(&(&r.binary, &r.id)) {
            return None;
        }
        if self.inside.as_ref().is_some_and(|n| r.section.is_some() || n.ids.contains(&(&r.binary, &r.id))) {
            return Some(format!("{r} is outside of the loop; only the loop itself can wait for it"));
        }
        let here = |p: &Placed| r.section.is_none() && p.binary == r.binary && p.instr.id == r.id;
        let of = self.all.iter().find(|p| p.instr.bodies.iter().flat_map(|b| &b.lines).any(here))?;
        Some(format!("{r} is inside of a loop; wait for the loop, {}:{}", of.binary, of.instr.id))
    }

    /// LP2: whether instruction `i` cannot see the value `v` because it is inside of a loop. If so, this is reported here.
    pub(super) fn hidden(&mut self, i: usize, v: &ValueName) -> bool {
        if self.stray(&v.layer).is_some() {
            return true; // `scopes` says so
        }
        let has = |p: &&&Placed| {
            let carried = matches!(p.instr.op.kind(), Kind::Loop { carry, .. } if carry.iter().any(|c| c.name == *v));
            carried || p.instr.bodies.iter().flat_map(|b| &b.lines).any(|p| p.instr.outs().any(|o| o.name == *v))
        };
        let Some(of) = self.all.iter().find(has).map(|p| p.instr.id.clone()) else { return false };
        self.bad(i, Rule::LP2, format!("{v} is there only inside of the loop {of}; what is read outside must be a result of the loop"));
        true
    }

    /// The name of a loop that these lines are not in.
    fn stray<'b>(&self, layer: &'b Option<Layer>) -> Option<&'b Name> {
        match layer {
            Some(Layer::Loop(l)) if self.inside.as_ref().is_none_or(|n| !n.loops.contains(&l)) => Some(l),
            _ => None,
        }
    }

    /// LP2 · LP5.
    pub(super) fn scopes(&mut self) {
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            let layers = std::iter::once(&ins.id.layer).chain(ins.outs().map(|o| &o.name.layer)).chain(ins.op.inputs().into_iter().map(|v| &v.layer));
            if let Some(l) = layers.filter_map(|l| self.stray(l)).next() {
                self.bad(i, Rule::LP2, format!("@{l} is the round of a loop {l}, but this line is not inside of one"));
            }
            let Some(owner) = self.inside.as_ref().map(|n| n.owner) else { continue };
            if let Some(o) = ins.outs().find(|o| !same_set(&o.ty.owner, owner)) {
                let whole = if owner.is_empty() { "all devices".to_string() } else { join(owner.iter().map(|c| format!("@{c}"))) };
                self.bad(i, Rule::LP5, format!("everything inside of a loop must be on the devices of its result, {whole}: {} : {}", o.name, o.ty));
            }
            if matches!(ins.op.kind(), Kind::Send { .. } | Kind::Move { .. }) {
                self.bad(i, Rule::LP5, format!("the same devices do every round of a loop, so there can be no {} inside of it", ins.op.mnemonic()));
            }
        }
    }

    /// LP1 · LP4, and all rules for the lines inside of instruction `i`.
    pub(super) fn bodies(&mut self, i: usize, marks: &mut Marks<'a>) {
        let ins = &self.all[i].instr;
        let (rounds, carry, body) = match (ins.op.kind(), &ins.bodies[..]) {
            (Kind::Loop { rounds, carry }, [body]) => (rounds, carry, body),
            (Kind::Loop { .. }, _) => return self.bad(i, Rule::F1, "a loop must have the lines of one round".to_string()),
            (_, []) => return,
            _ => return self.bad(i, Rule::F1, format!("only a loop can have lines inside of it, not {}", ins.op.mnemonic())),
        };
        let mut loops = self.inside.as_ref().map_or(vec![], |n| n.loops.clone());
        let name = &rounds.name;
        if name.as_str().bytes().all(|b| b.is_ascii_digit()) {
            self.bad(i, Rule::LP1, format!("the name of a loop must not be a number, because @{name} is then a layer"));
        }
        if self.levels.level(name).is_some() || self.topology.memory(name).is_some() || loops.contains(&name) {
            self.bad(i, Rule::LP1, format!("the name of a loop must differ from those of levels, of memories and of the loops around it: {name}"));
        }
        if rounds.count == 0 {
            self.bad(i, Rule::LP1, "a loop must have at least one round".to_string());
        }
        loops.push(name);

        let mut values = self.inside.as_ref().map_or(HashMap::new(), |n| n.values.clone());
        for (v, m) in &self.makers {
            values.extend(self.made(v).map(|ty| (*v, Given { ty, maker: Some(&self.all[m[0]].instr) })));
        }
        if carry.len() != ins.outs().count() || carry.len() != body.yields.len() {
            let (carries, yields, results) = (carry.len(), body.yields.len(), ins.outs().count());
            self.bad(i, Rule::LP4, format!("a loop must yield one value for each that it carries, and have one result for each: it carries {carries}, yields {yields} and has {results} results"));
        }
        for (c, o) in carry.iter().zip(ins.outs()) {
            let ty = &o.ty;
            if values.insert(&c.name, Given { ty, maker: None }).is_some() {
                self.bad(i, Rule::F4, format!("value {} must be made once only, but a loop carries it, and there is another one", c.name));
            }
            // like the result of an instruction, it can be on fewer devices than what it comes from
            let Some(first) = self.made(&c.first) else { continue };
            if !same(first, ty) || !first.owner.iter().all(|x| ty.owner.contains(x)) {
                self.bad(i, Rule::LP4, format!("what a loop carries must have one type from the first round to the result, but {} : {first} becomes {} : {ty}", c.first, o.name));
            }
        }

        let mut ids = self.inside.as_ref().map_or(HashSet::new(), |n| n.ids.clone());
        ids.extend(self.by_id.keys());
        let mut inner = Checker {
            topology: self.topology,
            part: Part { returns: None, ..self.part },
            levels: self.levels,
            added: self.added,
            sent: HashSet::new(),
            all: vec![],
            lines: vec![],
            first: self.lines[i] + 1,
            inside: Some(Inside { body, owner: &ins.out.ty.owner, loops, values, ids }),
            by_id: HashMap::new(),
            makers: HashMap::new(),
            readers: HashMap::new(),
            joins: self.joins.clone(),
            report: SystemReport::default(),
        }
        .with(&body.lines, in_block(self.all[i].binary.as_str(), &body.lines), self.lines[i] + 1);
        inner.check(marks);
        let line = self.lines[i] + ins.height() - 1;
        for (v, o) in body.yields.iter().zip(ins.outs()) {
            match inner.made(v) {
                None if inner.stray(&v.layer).is_some() => inner.bad_line(line, Rule::LP2, format!("{v} belongs to another loop")),
                None => inner.bad_line(line, Rule::F7, format!("some instruction must make {v}, which is yielded here")),
                Some(ty) if !same(ty, &o.ty) || !same_set(&ty.owner, &o.ty.owner) => {
                    inner.bad_line(line, Rule::LP4, format!("what a loop yields must have the type of its result, but {v} : {ty} becomes {} : {}", o.name, o.ty));
                }
                Some(_) => {}
            }
        }
        self.report.violations.extend(inner.report.violations);
        self.report.notes.extend(inner.report.notes);
    }
}

/// Whether two types say the same, without the owner.
fn same(a: &Type, b: &Type) -> bool {
    let fills = a.axes.iter().map(|x| x.size).eq(b.axes.iter().map(|x| x.size));
    a.elem == b.elem && a.memory == b.memory && fills && State::of(a).same_shape(&State::of(b))
}

#[cfg(test)]
mod tests {
    use crate::verify::verify_system;
    use crate::System;
    use test_case::test_case;

    /// Two loops, and a line that waits for them and for `also`.
    #[test_case("chip:e1@l" => "chip:e1@l is inside of a loop; wait for the loop, chip:lp1"; "a line of the first loop")]
    #[test_case("chip:e2@m" => "chip:e2@m is inside of a loop; wait for the loop, chip:lp2"; "a line of the second loop")]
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
        let r = verify_system(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}"))).unwrap();
        assert!(!r.violations.is_empty());
        r.violations.into_iter().map(|v| v.detail).find(|d| d.contains("loop")).unwrap_or("nothing about loops".to_string())
    }
}
