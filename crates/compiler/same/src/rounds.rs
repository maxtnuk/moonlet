//! Loops as lines, also those that give the values of all rounds as one tensor.
//!
//! `moonlet::unroll` writes a loop out if its rounds make no pieces. In a loop such as this one every round makes one entry of `all`:
//!
//! ```text
//! chip:lp1: loop l:3 carry s=x → last : {h:4} f32 ^, all : {tok:3, h:4} f32 ^
//!   chip:e1: silu s[h] → y : {h:4} f32 ^
//!   chip:e2: mul one[tok/l], y[h] → y.l : {tok:3/l, h:4} f32 ^chip
//!   yield y, y.l
//! ```
//!
//! If `one` is 1 everywhere, the entry is `y`. So the line `e2` is written as one that only moves `y`, and after the loop there is a line for `all`:
//!
//! ```text
//! chip:e1@0: silu x[h] → y@0
//! chip:e2@0: copy y@0[h] → y@0.l
//! …
//! chip:lp1: join y@0.l[], y@1.l[], y@2.l[] tok,tok,tok→tok → all : {tok:3, h:4} f32 ^
//! ```
//!
//! That line is not right as it stands, because no `y@0.l` has the axis `tok`. Only the comparison reads it, together with [`Written::ones`].
//! [`at_once`] takes loops that carry nothing. Any other loop that makes pieces stays as it is, and `moonlet::unroll` says that it cannot be written out.

mod at_once;

use crate::Unclear;
use moonlet::ops::Kind;
use moonlet::{Attr, Body, Digit, Instr, InstrId, Layer, Name, Op, Operand, Placed, Rounds, Size, System, Value, ValueName};
use std::collections::HashMap;

pub(crate) struct Written {
    pub(crate) system: System,
    /// The values that all rounds of a loop make together, and what each is only right with if it is 1 everywhere.
    pub(crate) ones: HashMap<ValueName, ValueName>,
}

impl Written {
    /// The system, which must have no violations.
    pub(crate) fn of(system: &System) -> Result<Written, Unclear> {
        let mut system = system.clone();
        let mut names = Names::of(&system.program.instrs);
        // before the others: a piece of one entry times that of another value looks like an entry times 1
        at_once::at_once(&mut system.program.instrs, None, &mut names);
        let (mut ones, mut joined) = (HashMap::new(), HashMap::new());
        for p in &mut system.program.instrs {
            let Some((new, stacks)) = without_pieces(p, &mut names) else { continue };
            *p = new;
            for s in stacks {
                ones.insert(s.line.instr.out.name.clone(), s.one);
                joined.insert(s.last, s.line);
            }
        }
        let mut system = system.unroll()?;
        // the last round is written after all others, and before what reads the loop
        for p in std::mem::take(&mut system.program.instrs) {
            let line = joined.remove(&p.instr.out.name);
            system.program.instrs.push(p);
            system.program.instrs.extend(line);
        }
        Ok(Written { system, ones })
    }
}

/// How often a name is used in the whole program, whatever the layer.
struct Names {
    values: HashMap<ValueName, usize>,
    ids: HashMap<Name, usize>,
}

fn bare(v: &ValueName) -> ValueName {
    ValueName { layer: None, ..v.clone() }
}

impl Names {
    fn of(lines: &[Placed]) -> Names {
        let mut all = Names { values: HashMap::new(), ids: HashMap::new() };
        all.add(lines);
        all
    }

    fn add(&mut self, lines: &[Placed]) {
        for i in lines.iter().map(|p| &p.instr) {
            *self.ids.entry(i.id.name.clone()).or_default() += 1;
            i.outs().for_each(|o| *self.values.entry(bare(&o.name)).or_default() += 1);
            if let Kind::Loop { carry, .. } = i.op.kind() {
                carry.iter().for_each(|c| *self.values.entry(bare(&c.name)).or_default() += 1);
            }
            i.bodies.iter().for_each(|b| self.add(&b.lines));
        }
    }

    /// A name for `v` with the round of the loop `l` in it, which nothing else has in any round.
    fn value(&mut self, v: &ValueName, l: &Name) -> ValueName {
        let mut new = bare(v);
        if self.values.get(&new).is_some_and(|n| *n > 1) {
            new.base = numbered(&v.base, |base| self.values.contains_key(&ValueName { base: base.clone(), ..new.clone() }));
            self.values.insert(new.clone(), 1);
        }
        ValueName { layer: Some(Layer::Loop(l.clone())), ..new }
    }

    fn id(&mut self, id: &InstrId, l: &Name) -> InstrId {
        let mut name = id.name.clone();
        if self.ids.get(&name).is_some_and(|n| *n > 1) {
            name = numbered(&name, |n| self.ids.contains_key(n));
            self.ids.insert(name.clone(), 1);
        }
        InstrId { name, layer: Some(Layer::Loop(l.clone())) }
    }
}

/// `y_2`, or the next one that is free.
fn numbered(name: &Name, taken: impl Fn(&Name) -> bool) -> Name {
    (2..).filter_map(|n| Name::new(&format!("{name}_{n}"))).find(|n| !taken(n)).expect("there are more numbers than names")
}

/// The values of all rounds, as a line after the loop.
struct Stacked {
    line: Placed,
    /// The value of the last round.
    last: ValueName,
    one: ValueName,
}

/// A line of a body that gives its round's entry of a new axis: `mul one[tok/l], y[h] → y.l : {tok:3/l, h:4}`.
struct Entry<'a> {
    one: &'a ValueName,
    of: &'a Operand,
    axis: usize,
}

impl<'a> Entry<'a> {
    fn of(i: &'a Instr, rounds: &Rounds) -> Option<Entry<'a>> {
        let own = |split: &[Digit]| matches!(split, [Digit { level, part: None }] if *level == rounds.name);
        let axis = i.out.ty.axes.iter().position(|a| own(&a.split) && a.size == Size::Exact(rounds.count))?;
        let [a, b] = i.op.operands() else { return None };
        let is_one = |x: &Operand| matches!(&x.axes[..], [only] if only.name == i.out.ty.axes[axis].name && own(&only.split));
        let (one, of) = if is_one(a) { (a, b) } else if is_one(b) { (b, a) } else { return None };
        (i.op.mnemonic() == "mul").then_some(Entry { one: &one.value, of, axis })
    }
}

/// The loop with values in the place of their pieces, and what puts these together. `None` if it makes no pieces, or others.
fn without_pieces(p: &Placed, names: &mut Names) -> Option<(Placed, Vec<Stacked>)> {
    let Kind::Loop { rounds, .. } = p.instr.op.kind() else { return None };
    let [body] = &p.instr.bodies[..] else { return None };
    if !body.lines.iter().any(|q| Entry::of(&q.instr, rounds).is_some()) {
        return None;
    }
    if body.lines.iter().any(|q| !q.instr.bodies.is_empty()) {
        return None;
    }
    let own: HashMap<ValueName, ValueName> = body.lines.iter().flat_map(|q| q.instr.outs()).map(|o| (o.name.clone(), names.value(&o.name, &rounds.name))).collect();
    let ids: HashMap<InstrId, InstrId> = body.lines.iter().map(|q| (q.instr.id.clone(), names.id(&q.instr.id, &rounds.name))).collect();
    let now = |v: &ValueName| own.get(v).unwrap_or(v).clone();
    let mut lines = vec![];
    let mut outs: Vec<Value> = p.instr.outs().cloned().collect();
    let mut stacks = vec![];
    for q in &body.lines {
        let mut new = q.clone();
        if let Some(e) = Entry::of(&q.instr, rounds) {
            let mut at = (0..body.yields.len()).filter(|k| body.yields[*k] == q.instr.out.name);
            let (Some(k), None) = (at.next(), at.next()) else { return None };
            if own.contains_key(e.one) {
                return None;
            }
            new.instr.op = Op::new("copy", vec![e.of.clone()], vec![]).ok()?;
            new.instr.out.ty.axes.remove(e.axis);
            let name = now(&q.instr.out.name);
            let round = |n: usize| name.in_rounds(|_| Some(n));
            let axis = q.instr.out.ty.axes[e.axis].name.clone();
            let each = (0..rounds.count).map(|n| Operand { value: round(n), axes: vec![] }).collect();
            // one round makes no `join`, and then the loop stays as it is
            let op = Op::new("join", each, vec![Attr::Join { from: vec![axis.clone(); rounds.count], to: axis }]).ok()?;
            let last = round(rounds.count - 1);
            // the loop still gives a value there: that of the last round, under its own name
            let all = std::mem::replace(&mut outs[k], Value { name: last.clone(), ty: new.instr.out.ty.clone() });
            let instr = Instr { op, out: all, more: vec![], after: vec![], bodies: vec![], id: p.instr.id.clone() };
            stacks.push(Stacked { line: Placed { binary: p.binary.clone(), instr }, last, one: e.one.clone() });
        }
        let i = &mut new.instr;
        i.id = ids[&i.id].clone();
        if !matches!(i.op.kind(), Kind::Load { .. }) {
            i.op.operands_mut().iter_mut().for_each(|x| x.value = now(&x.value));
        }
        std::iter::once(&mut i.out).chain(&mut i.more).for_each(|o| o.name = now(&o.name));
        i.after.iter_mut().for_each(|r| r.id = ids.get(&r.id).unwrap_or(&r.id).clone());
        lines.push(new);
    }
    let body = Body { lines, yields: body.yields.iter().map(now).collect() };
    let mut outs = outs.into_iter();
    let instr = Instr { out: outs.next()?, more: outs.collect(), bodies: vec![body], ..p.instr.clone() };
    Some((Placed { binary: p.binary.clone(), instr }, stacks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The example of the module, with another loop before it that uses `more` as a name.
    fn system(more: &str, count: usize) -> System {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{h:4}} f32 ^
  chip:ld2: load one ← ext → one : {{tok:{count}}} f32 ^
  chip:{more}: silu x[h] → {more} : {{h:4}} f32 ^  after(chip:ld1)
  chip:lp1: loop l:{count} carry s=x → last : {{h:4}} f32 ^, all : {{tok:{count}, h:4}} f32 ^  after(chip:ld1, chip:ld2)
    chip:e1: silu s[h] → y : {{h:4}} f32 ^
    chip:e2: mul one[tok/l], y[h] → y.l : {{tok:{count}/l, h:4}} f32 ^chip  after(chip:e1)
    yield y, y.l
  chip:e9: silu all[tok, h] → z : {{tok:{count}, h:4}} f32 ^  after(chip:lp1)
  return z
");
        let system = System::parse("s", &text).unwrap();
        assert_eq!(system.verify().unwrap().violations, []);
        system
    }

    fn lines(system: &System) -> Vec<String> {
        let w = Written::of(system).unwrap();
        assert_eq!(w.ones.iter().map(|(all, one)| format!("{all} {one}")).collect::<Vec<_>>(), ["all one"]);
        w.system.program.instrs.iter().skip(3).map(|p| format!("{}: {} → {}", p.at(), p.instr.op, p.instr.out.name)).collect()
    }

    /// Before what reads it, and after all rounds.
    #[test]
    fn a_line_for_all_rounds() {
        let want = ["chip:e1@0: silu x[h] → y@0", "chip:e2@0: copy y@0[h] → y@0.l", "chip:e1@1: silu y@0[h] → last", "chip:e2@1: copy last[h] → y@1.l",
            "chip:lp1: join y@0.l[], y@1.l[] tok,tok→tok → all", "chip:e9: silu all[tok, h] → z"];
        assert_eq!(lines(&system("w", 2)), want);
    }

    /// `y` is a value and `e1` an instruction outside of the loop, and both also inside of another one.
    #[test_case("y", &["chip:e1@0: silu x[h] → y_2@0", "chip:e2@0: copy y_2@0[h] → y@0.l"]; "a value")]
    #[test_case("e1", &["chip:e1_2@0: silu x[h] → y@0", "chip:e2@0: copy y@0[h] → y@0.l"]; "an instruction")]
    fn names_that_are_used_already(more: &str, want: &[&str]) {
        // names in a body differ from those around it, but `y@0` is another name than `y`
        let mut s = system("w", 2);
        let other = &mut s.program.instrs.iter_mut().find(|p| p.instr.id.name.as_str() == "w").unwrap().instr;
        if more == "y" {
            other.out.name = ValueName { layer: Some(Layer::Number(0)), base: Name::new("y").unwrap(), suffix: vec![] };
        } else {
            other.id = InstrId { name: Name::new("e1").unwrap(), layer: Some(Layer::Number(0)) };
        }
        assert_eq!(lines(&s)[..2], *want);
    }

    /// One round makes no `join`, so the loop stays and cannot be written out.
    #[test]
    fn one_round() {
        assert!(matches!(Written::of(&system("w", 1)), Err(Unclear::Unroll(moonlet::error::UnrollError::Pieces { .. }))));
    }

    #[test_case("a", &["a_2"] => "a_3"; "the next one that is free")]
    #[test_case("a", &["a_3"] => "a_2"; "the first one")]
    fn numbers_of_names(name: &str, taken: &[&str]) -> String {
        numbered(&Name::new(name).unwrap(), |n| taken.contains(&n.as_str())).to_string()
    }
}
