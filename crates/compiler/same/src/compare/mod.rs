//! The system as expressions, and the first line whose expression the model does not have. `trust` writes what an instruction must compute that is
//! taken on trust.

mod pieces;
mod probe;
mod proof;
mod stacked;
mod trust;

use pieces::Piece;
use proof::Proof;
use crate::expr::{text, Expr, Exprs, Id, Lines, Model, Origin, MOVES};
use crate::rounds::Written;
use crate::{Answer, Difference, Same, Trusted, Unclear};
use moonlet::ops::{Instructions, Kind};
use moonlet::{Instr, Layer, Loaded, Name, Op, Placed, System, Type, ValueName};
use moonlet_logical::flat::Value;
use moonlet_logical::{Ident, Pos, Problem};
use std::collections::{BTreeSet, HashMap, HashSet};

pub(crate) struct Comparison<'a> {
    exprs: &'a mut Exprs,
    model: &'a Model<'a>,
    lines: Lines,
    /// Instructions of which it is known what they compute: the standard ones, and those of the model.
    known: HashSet<String>,
    /// Instructions that somebody says compute the value of the model that has the name of their result.
    trust: &'a [&'a str],
    /// What they must compute for that, or why it cannot be so; by the first result.
    trusted: HashMap<ValueName, Result<String, Failed>>,
    system: &'a System,
    types: HashMap<&'a ValueName, &'a Type>,
    /// Values that are a part of another one, see [`pieces`].
    pieces: HashMap<ValueName, Piece>,
    /// The names that the model gives to an axis of a value with `rename`.
    renames: HashMap<(Id, Name), Vec<Name>>,
    /// See [`Written::ones`].
    ones: &'a HashMap<ValueName, ValueName>,
}

/// A returned value that is not the one that the model returns at its place.
struct Returned<'a> {
    name: &'a ValueName,
    id: Id,
    want: Id,
}

enum Failed {
    Different(Problem),
    Unclear(Unclear),
}

impl<'a> Comparison<'a> {
    /// `known` are the instructions with parts. An error if one of `trust` cannot be taken on trust.
    pub(crate) fn new(exprs: &'a mut Exprs, model: &'a Model<'a>, Written { system, ones }: &'a Written, known: &Instructions, trust: &'a [&'a str]) -> Result<Comparison<'a>, Unclear> {
        let lines = Lines::new(known);
        let standard = Instructions::standard().names().into_iter().map(String::from);
        let known: HashSet<String> = standard.chain(model.origins.keys().map(|id| exprs.get(*id).op.clone())).collect();
        for name in trust {
            if known.contains(*name) {
                return Err(Unclear::Compared { op: name.to_string() });
            }
            if !system.program.instrs.iter().any(|p| p.instr.op.mnemonic() == *name) {
                return Err(Unclear::NoLine { op: name.to_string() });
            }
        }
        let types = system.program.instrs.iter().flat_map(|p| p.instr.outs()).map(|o| (&o.name, &o.ty)).collect();
        let mut renames: HashMap<(Id, Name), Vec<Name>> = HashMap::new();
        for id in model.origins.keys().copied().collect::<BTreeSet<_>>() {
            let e = exprs.get(id);
            if let ("rename", [from, to]) = (e.op.as_str(), &e.attrs[..]) && let (Some(from), Some(to)) = (Name::new(from), Name::new(to)) {
                renames.entry((e.reads[0], from)).or_default().push(to);
            }
        }
        Ok(Comparison { exprs, model, lines, known, trust, trusted: HashMap::new(), system, types, pieces: HashMap::new(), renames, ones })
    }

    /// Compares all lines, and then what is returned.
    pub(crate) fn answer(mut self) -> Result<Answer, Unclear> {
        for p in &self.system.program.instrs {
            if let Some(d) = self.line(p)? {
                return Ok(Answer::Different(d));
            }
        }
        let mut open = None;
        for (name, (want, _)) in self.system.returns.iter().zip(&self.model.returned) {
            let id = self.lines.read("return", name)?;
            if id != *want {
                match self.first(&Returned { name, id, want: *want }) {
                    Ok(d) => return Ok(Answer::Different(d)),
                    // another result can be certainly different
                    Err(why) => open = open.or(Some(why)),
                }
            }
        }
        let different = |message: String| Ok(Answer::Different(Difference { at: None, problem: Problem::error(self.model.function.site.pos, message) }));
        if self.system.returns.len() != self.model.returned.len() {
            return different(format!("the plan returns {} values, but the model returns {}", self.system.returns.len(), self.model.returned.len()));
        }
        if let Some(why) = open {
            return Err(why);
        }
        let mut divided = vec![];
        for (name, (_, value)) in self.system.returns.iter().zip(&self.model.returned) {
            let Some(ty) = self.system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| v.name == *name).map(|v| &v.ty) else { continue };
            if let Some(why) = another_form(ty, value) {
                return different(format!("the plan returns {} as {ty}, {why}", value.name));
            }
            if ty.axes.iter().any(|a| !a.split.is_empty()) {
                divided.push((name.clone(), ty.clone()));
            }
        }
        Ok(Answer::Same(Same { trusted: self.all_trusted()?, divided }))
    }

    /// The values that the result is computed from, and itself.
    fn needed(&self) -> HashSet<&ValueName> {
        let mut needed = self.system.returns.iter().collect::<HashSet<_>>();
        for p in self.system.program.instrs.iter().rev() {
            if p.instr.outs().any(|o| needed.contains(&o.name)) {
                needed.extend(p.instr.reads());
            }
        }
        needed
    }

    /// Notes what a line makes. Gives a difference only for an input that is not that of the model.
    fn line(&mut self, p: &Placed) -> Result<Option<Difference>, Unclear> {
        let i = &p.instr;
        if let Some(id) = self.stacked(p)?.or_else(|| self.entry(i)) {
            self.lines.values.insert(i.out.name.clone(), id);
            return Ok(None);
        }
        match i.op.kind() {
            Kind::Load { at: [], .. } => match self.load(i) {
                Ok(id) => {
                    self.lines.values.insert(i.out.name.clone(), id);
                }
                Err(problem) => return Ok(Some(Difference { at: Some(p.at()), problem })),
            },
            Kind::Compute if self.trust.contains(&i.op.mnemonic()) => {
                let reads = i.op.operands().iter().map(|o| self.lines.read(p.at(), &o.value)).collect::<Result<Vec<_>, _>>()?;
                let done = self.take(p, &reads);
                let ids = match &done {
                    Ok((ids, _)) => ids.clone(),
                    // something that the model does not have, so that whatever needs it is different
                    Err(_) => i.outs().map(|o| self.exprs.add(Expr { op: i.op.mnemonic().into(), attrs: vec![p.at().to_string()], reads: reads.clone(), result: 0, elem: o.name.to_string() })).collect(),
                };
                self.lines.values.extend(i.outs().map(|o| o.name.clone()).zip(ids));
                self.trusted.insert(i.out.name.clone(), done.map(|d| d.1));
            }
            _ => {
                self.lines.step(self.exprs, p)?;
                self.piece(i);
            }
        }
        Ok(None)
    }

    /// The values of the model that the results of a line are taken for, and what the line must compute for that.
    fn take(&self, p: &Placed, reads: &[Id]) -> Result<(Vec<Id>, String), Failed> {
        let i = &p.instr;
        let mut made = vec![];
        for o in i.outs() {
            let Some((id, origin)) = self.of_name(&o.name) else {
                let op = i.op.mnemonic().to_string();
                return Err(Failed::Unclear(Unclear::NoValue { at: p.at().to_string(), op, value: whole_name(&o.name) }));
            };
            let v = &origin.value;
            let axes = |all: &mut Vec<&str>| all.sort_unstable();
            let (mut have, mut want): (Vec<_>, Vec<_>) = (o.ty.axes.iter().map(|a| a.name.as_str()).collect(), v.axes.iter().map(|a| a.0.as_str()).collect());
            axes(&mut have);
            axes(&mut want);
            if have != want || o.ty.elem != v.elem {
                return Err(Failed::Different(self.at_origin(origin, format!("{}: {} makes {} : {}, but {} of the model is {v}", p.at(), i.op.mnemonic(), o.name, o.ty, origin.name))));
            }
            made.push(id);
        }
        let names = self.operand_names(i);
        self.model.function(self.exprs, i.op.mnemonic(), &names, reads, &made).map_err(|(of, needs)| {
            let o = &self.model.origins[&of];
            let what = if of == needs { "reads nothing that this is computed from".into() } else { format!("does not read {}, from which this is computed", self.name(needs)) };
            Failed::Different(self.at_origin(o, format!("{}: {} is taken for {} of the model, but {what}", p.at(), i.op, o.name)))
        }).map(|f| (made, f))
    }

    /// The value of the model with this name. What is returned, or its pieces, can have another name there.
    fn of_name(&self, name: &ValueName) -> Option<(Id, &Origin<'_>)> {
        let returned = self.system.returns.iter().position(|r| whole_name(name) == whole_name(r)).and_then(|k| self.model.returned.get(k));
        let id = match returned {
            Some((id, _)) => *id,
            None => *self.model.named.get(&whole_name(name))?,
        };
        Some((id, self.model.origins.get(&id)?))
    }

    /// Those of the `op` line, or, if the file has none, those of the values. Every one is a name in the language of the model.
    fn operand_names(&self, i: &Instr) -> Vec<String> {
        let def = self.system.ops.iter().find(|d| d.name() == i.op.mnemonic());
        let given: Vec<String> = match def {
            Some(d) => text(&d.operands().collect::<Vec<_>>()),
            None => i.op.operands().iter().map(|o| o.value.base.to_string()).collect(),
        };
        let mut names: Vec<String> = vec![];
        for (k, n) in given.into_iter().enumerate() {
            names.push(if Ident::new(&n).is_some() && n != "inf" && !names.contains(&n) { n } else { format!("operand_{k}") });
        }
        names
    }

    fn at_origin(&self, o: &Origin, message: String) -> Problem {
        Problem { calls: o.site.calls.to_vec(), ..Problem::error(o.site.pos, message) }
    }

    /// The instructions that the answer rests on: those that the result needs. An error if one kernel would have to compute two things.
    fn all_trusted(&self) -> Result<Vec<Trusted>, Unclear> {
        let needed = self.needed();
        let mut all: Vec<Trusted> = vec![];
        let mut calls: HashMap<String, (&Placed, &String)> = HashMap::new();
        for p in self.system.program.instrs.iter().filter(|p| p.instr.outs().any(|o| needed.contains(&o.name))) {
            let Some(Ok(function)) = self.trusted.get(&p.instr.out.name) else { continue };
            let (first, one) = *calls.entry(without_names(&p.instr.op)).or_insert((p, function));
            if one != function {
                let op = p.instr.op.mnemonic().to_string();
                return Err(Unclear::TwoMeanings { op, first: first.at().to_string(), one: one.clone(), second: p.at().to_string(), other: function.clone() });
            }
            match all.iter_mut().find(|t| t.function == *function) {
                Some(t) => t.lines += 1,
                None => all.push(Trusted { op: p.instr.op.mnemonic().into(), first: p.at(), lines: 1, function: function.clone() }),
            }
        }
        Ok(all)
    }

    /// `W@2` is entry 2 of the only axis that the input `W` of the model has and the line does not. With `W[layer:4=2, h]` the line names the axis, and
    /// has to have all axes of the model.
    fn load(&mut self, i: &Instr) -> Result<Id, Problem> {
        let Loaded { source, ty, entry } = &i.loaded().expect("it is a load");
        let name = source.base.as_str();
        let inputs = &self.model.function.inputs;
        let own = if let Some(Layer::Number(l)) = source.layer { self.model.files.get(&(name.to_string(), l)) } else { None };
        let whole = inputs.iter().map(|i| (i, i.whole.as_ref().unwrap_or(&i.value))).find(|(_, v)| v.name == name);
        // the layers around another one read an entry each of the weight `p_w_l1`
        let Some((input, v)) = own.map(|i| (*i, &i.value)).or(whole).or_else(|| inputs.iter().map(|i| (i, &i.value)).find(|(i, v)| !i.is_direct() && v.name == name)) else {
            return Err(Problem::error(self.model.function.site.pos, format!("the plan loads {source}, but the model has no input {name}")));
        };
        let size = |axis: &str, n: Option<usize>| n.or_else(|| self.model.flat.bounds.iter().find(|(a, _)| a == axis).map(|x| x.1));
        let mut want: Vec<(String, Option<usize>)> = v.axes.iter().map(|(a, n)| (a.clone(), size(a, *n))).collect();
        let have: Vec<(String, Option<usize>)> = ty.axes.iter().map(|a| (a.name.to_string(), a.size.actual().or(a.size.bound()))).collect();
        let mut id = self.model.named[&v.name];
        if let (Some(Layer::Number(l)), None) = (&source.layer, own) {
            let layer = want.iter().position(|(a, _)| !have.iter().any(|(b, _)| a == b));
            let Some(layer) = layer.map(|k| want.remove(k)).filter(|(_, n)| n.is_none_or(|n| *l < n)) else {
                return Err(Problem::error(input.site.pos, format!("the plan loads {source}, but the model has no entry {l} of {v}")));
            };
            id = self.exprs.add(Expr::select(id, &layer.0, *l, v.elem.to_string()));
        }
        for (axis, at) in entry {
            // the loops were written out
            let Layer::Number(n) = at else { return Err(Problem::error(input.site.pos, format!("the plan loads another entry of {source} in every round"))) };
            id = self.exprs.add(Expr::select(id, ty.axes[*axis].name.as_str(), *n, v.elem.to_string()));
        }
        if want != have || v.elem != ty.elem {
            return Err(Problem::error(input.site.pos, format!("the plan loads {source} : {ty}, but the model has {v}")));
        }
        Ok(id)
    }

    /// The first line that the result needs and that makes something else than the model: an expression that the model does not have, or
    /// that of another name. All that it reads is in the model. An error if nothing says what the line computes, or if the result can be the
    /// same all the same.
    fn first(&self, returned: &Returned) -> Result<Difference, Unclear> {
        let needed = self.needed();
        let sums: HashSet<&str> = self.lines.parts.values().map(|(_, p)| p.sum).collect();
        let other = |o: &moonlet::Value, id: &Id| !self.system.returns.contains(&o.name) && self.model.named.get(&o.name.to_string()).is_some_and(|m| m != id);
        let new = |p: &&Placed| p.instr.outs().filter(|o| needed.contains(&o.name)).any(|o| {
            let id = &self.lines.values[&o.name];
            let in_model = |id: &Id| self.model.origins.contains_key(id);
            // the name of a piece says nothing, because the model has only the whole value
            !self.pieces.get(&o.name).is_some_and(|p| p.is_in_order() && in_model(&p.of)) && (!in_model(id) || other(o, id))
        });
        let mut lines = self.system.program.instrs.iter().filter(|p| !MOVES.contains(&p.instr.op.mnemonic())).filter(new);
        // the sum of an instruction in parts is not in the model, and its last part says whether it is right. A loop counts its rounds with
        // numbers that are not there either, and what it reads with them says that
        let counts = |p: &Placed| p.instr.op.mnemonic() == "position" || self.exprs.number(self.lines.values[&p.instr.out.name]).is_some();
        let line = lines.clone().find(|p| !sums.contains(p.instr.op.mnemonic()) && !counts(p) && !self.only_entries(p));
        // a right value in the wrong place, although it was counted in another way
        let line = line.or_else(|| lines.next().filter(|_| !self.model.origins.contains_key(&returned.id)));
        let mut d = match line {
            Some(p) if self.trusted.contains_key(&p.instr.out.name) => match &self.trusted[&p.instr.out.name] {
                Err(Failed::Unclear(why)) => return Err(why.clone()),
                Err(Failed::Different(problem)) => Difference { at: Some(p.at()), problem: problem.clone() },
                Ok(_) => unreachable!("it is a value of the model"),
            },
            Some(p) if !self.known.contains(p.instr.op.mnemonic()) => {
                return Err(Unclear::Op { at: p.at().to_string(), op: p.instr.op.mnemonic().into() });
            }
            Some(p) => Difference { at: Some(p.at()), problem: self.explain(p, returned) },
            None => {
                let (a, b) = (self.name(returned.id), self.name(returned.want));
                Difference { at: None, problem: Problem::error(self.model.function.site.pos, format!("the plan returns {}, which is {a} in the model, but the model returns {b}", returned.name)) }
            }
        };
        let (here, want) = (self.exprs.get(returned.id), self.exprs.get(returned.want));
        let other_elem = || (here.elem != want.elem).then(|| format!("the result is {} here and {} in the model", here.elem, want.elem));
        let of_lines = self.system.program.instrs.iter().flat_map(|p| p.instr.outs()).filter_map(|o| Some((*self.lines.values.get(&o.name)?, o.ty.axes.len())));
        let axes = of_lines.chain(self.model.origins.iter().map(|(id, o)| (*id, o.value.axes.len()))).collect();
        let proof = Proof { exprs: self.exprs, known: &self.known, sizes: &self.model.flat.sizes, axes: &axes };
        match proof.differ(returned.id, returned.want).or_else(other_elem) {
            Some(why) => {
                d.problem.help.push(why);
                Ok(d)
            }
            None => Err(Unclear::Unproven(Box::new(d))),
        }
    }

    fn name(&self, id: Id) -> &str {
        self.model.origins.get(&id).map_or("a value that the model does not have", |o| &o.name)
    }

    fn explain(&self, p: &Placed, returned: &Returned) -> Problem {
        let i = &p.instr;
        let (id, line) = (self.lines.values[&i.out.name], format!("{}: {}", p.at(), i.op));
        let Some((want, o)) = self.meant(i, id, returned) else {
            return Problem::error(Pos::NONE, format!("{line}: the model computes nothing like this"));
        };
        let (a, b) = (self.exprs.get(id), self.exprs.get(want));
        if let Some(why) = self.other_rounds(id, want) {
            return self.at_origin(o, format!("{}: {} is not {} of the model: {why}", p.at(), i.out.name, o.name));
        }
        let mut why = vec![];
        if a.op != b.op {
            why.push(format!("it is {} here and {} in the model", a.op, b.op));
        } else {
            if a.attrs != b.attrs {
                why.push(format!("it has {} here and {} in the model", a.attrs.join(", "), b.attrs.join(", ")));
            }
            // those that both read say nothing, as often as both do
            let only = |x: &Expr, y: &Expr| {
                let mut left = y.reads.clone();
                let new = x.reads.iter().filter(|r| left.iter().position(|l| l == *r).map(|k| left.swap_remove(k)).is_none());
                new.map(|r| self.name(*r)).collect::<Vec<_>>().join(", ")
            };
            match (only(a, b), only(b, a)) {
                (x, y) if x.is_empty() && y.is_empty() && a.reads != b.reads => why.push("it reads the same values in another order than the model".into()),
                (x, y) if x != y => why.push(format!("it reads {} here and {} in the model", some(&x), some(&y))),
                _ => {}
            }
            if a.elem != b.elem {
                why.push(format!("the result is {} here and {} in the model", a.elem, b.elem));
            }
        }
        self.at_origin(o, format!("{line} is not {} of the model: {}", o.name, why.join("; ")))
    }

    /// The line of the model that has the name of the result; or the only one that reads the same or does the same with a part of it.
    fn meant(&self, i: &Instr, id: Id, returned: &Returned) -> Option<(Id, &Origin<'_>)> {
        let named = if id == returned.id { Some(returned.want) } else { self.model.named.get(&whole_name(&i.out.name)).copied() };
        let e = self.exprs.get(id);
        let near = || {
            let common = |x: &Id| self.exprs.get(*x).reads.iter().filter(|r| e.reads.contains(r)).count();
            self.model.origins.keys().copied().filter(|x| common(x) > 0).max_by_key(|x| (common(x), self.exprs.get(*x).op == e.op, std::cmp::Reverse(*x)))
        };
        let id = named.or_else(near)?;
        Some((id, self.model.origins.get(&id)?))
    }
}

/// What is wrong with the right value `v` of the model, also after its pieces are put together. The padding of a divided axis belongs to
/// the pieces.
fn another_form(ty: &Type, v: &Value) -> Option<&'static str> {
    let partial = matches!(&ty.placement, moonlet::Placement::Marks(m) if m.iter().any(|m| m.kind != moonlet::MarkKind::Replicated));
    let ordered = ty.axes.iter().map(|a| a.name.as_str()).eq(v.axes.iter().map(|(a, _)| a.as_str()));
    match () {
        _ if partial => Some("which is only a part of a sum"),
        _ if ty.axes.iter().any(|a| a.split.is_empty() && a.size.is_padded()) => Some("which still has its padding"),
        _ if !ordered => Some("which has its axes in another order"),
        _ => None,
    }
}

/// What a kernel gets besides the values: the axes and the attributes.
fn without_names(op: &Op) -> String {
    let mut op = op.clone();
    let x = ValueName { base: Name::new("x").expect("a name"), layer: None, suffix: vec![] };
    op.operands_mut().iter_mut().for_each(|o| o.value = x.clone());
    op.to_string()
}

/// Without what is added for its pieces: `y@2` for `y.p@2`.
fn whole_name(v: &ValueName) -> String {
    ValueName { suffix: vec![], ..v.clone() }.to_string()
}

fn some(names: &str) -> &str {
    if names.is_empty() { "nothing else" } else { names }
}

#[cfg(test)]
mod tests {
    use crate::{same, Answer, Unclear};
    use moonlet::ops::Instructions;
    use moonlet::System;
    use test_case::test_case;

    const MODEL: &str = "f(x : {t:4, h:4}, w : {layer:2, h}):\n  return rmsnorm(x * w[layer=1], over=h)\n";

    /// The lines after the topology, of a system with two chips.
    fn compared(load: &str, sum: &str, apply: &str) -> Result<Answer, Unclear> {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op cubes x{{*, over}} → {{*}} sum over

program
  chip:ld1: load x ← ext → x : {{t:4, h:4/chip}} f32
  chip:ld2: load {load}
  chip:e1: mul x[t, h/chip], w@1[h/chip] → a : {{t:4, h:4/chip}} f32  after(chip:ld1, chip:ld2)
  chip:e2: {sum}[t, h/chip] over=h → s.p : {{t:4}} f32 +chip  after(chip:ld1, chip:e1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {{t:4}} f32 ^  after(chip:e2)
  chip:e3: rmsnorm_apply a[t, h/chip], s[t] over=h {apply} → y.s : {{t:4, h:4/chip}} f32  after(chip:e1, nvswitch:ar1)
  nvswitch:ag1: all_gather y.s group=chip axis=h order=[0 1] → y : {{t:4, h:4}} f32 ^  after(chip:e3)
  return y
");
        let model = moonlet_logical::flatten(&MODEL.parse().unwrap(), Default::default()).unwrap().0;
        same(&model, "f", &System::parse("s", &text).unwrap_or_else(|e| panic!("{e}")), &Instructions::standard(), &[])
    }

    /// The message if it is not the same.
    fn found(load: &str, sum: &str, apply: &str) -> String {
        match compared(load, sum, apply) {
            Ok(Answer::Same(_)) => String::new(),
            Ok(Answer::Different(d)) => d.problem.message,
            Err(Unclear::Unproven(d)) => format!("unproven: {}", d.problem.message),
            Err(why) => panic!("{why}"),
        }
    }

    /// Nothing says that a part which reads another sum than its own computes the same.
    #[test]
    fn a_sum_of_something_else_than_squares() {
        assert_eq!(compared(LOAD, "cubes a", "eps=1e-5"), Err(Unclear::Op { at: "chip:e2".into(), op: "cubes".into() }));
    }

    const LOAD: &str = "w@1 ← ext → w@1 : {h:4/chip} f32";

    #[test_case(LOAD, "sumsq a", "eps=1e-5", ""; "both parts of an instruction")]
    #[test_case(LOAD, "sumsq x", "eps=1e-5", "unproven: chip:e3: rmsnorm_apply a[t, h/chip], s[t] over=h eps=1e-5 is not f of the model: it is rmsnorm_apply here and rmsnorm in the model"; "the sum of something else")]
    #[test_case(LOAD, "sumsq a", "eps=0.5", "over=h, eps=0.5 here"; "another number in the last part")]
    #[test_case("w@2 ← ext → w@1 : {h:4/chip} f32", "sumsq a", "eps=1e-5", "no entry 2 of w : {layer:2, h:4} f32"; "a layer that is not there")]
    #[test_case("w@1 ← ext → w@1 : {h:4/chip} f64", "sumsq a", "eps=1e-5", "but the model has w : {layer:2, h:4} f32"; "another element type")]
    #[test_case("w@1 ← ext → w@1 : {h:8/chip} f32", "sumsq a", "eps=1e-5", "but the model has w : {layer:2, h:4} f32"; "another size")]
    #[test_case("v@1 ← ext → w@1 : {h:4/chip} f32", "sumsq a", "eps=1e-5", "the model has no input v"; "an input that is not there")]
    fn what_is_found(load: &str, sum: &str, apply: &str, want: &str) {
        let message = found(load, sum, apply);
        assert!(message.contains(want) && message.is_empty() == want.is_empty(), "{message}");
    }

    /// `x` has the axis `t` that the line does not have, but another entry of another input is not what the model reads.
    #[test]
    fn another_input() {
        assert!(!found("x@1 ← ext → w@1 : {h:4/chip} f32", "sumsq a", "eps=1e-5").is_empty());
        assert!(!found("w@0 ← ext → w@1 : {h:4/chip} f32", "sumsq a", "eps=1e-5").is_empty());
    }
}
