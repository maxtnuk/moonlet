//! The system as expressions, and the first line whose expression the model does not have.

use crate::expr::{text, Expr, Exprs, Id};
use crate::model::{input, select, Model, Origin};
use crate::{Answer, Difference, Unclear};
use moonlet::ops::{InParts, Instructions, Kind};
use moonlet::{Attr, Instr, InstrRef, Layer, Op, Placed, System, Type, ValueName};
use moonlet_logical::flat::Value;
use moonlet_logical::{Pos, Problem};
use std::collections::{HashMap, HashSet};

/// What only moves pieces, or adds them up: the whole value stays the same.
const MOVES: [&str; 7] = ["all_reduce", "switch_reduce", "all_gather", "send", "copy", "pad", "trim"];

struct Reader<'a> {
    exprs: &'a mut Exprs,
    model: &'a Model<'a>,
    /// Instructions that are done in parts, by the name of the one that gives the result.
    parts: HashMap<&'static str, (&'static str, InParts)>,
    values: HashMap<ValueName, Id>,
    /// Instructions of which it is known what they compute: the standard ones, and those of the model.
    known: HashSet<String>,
}

pub(crate) fn compare(exprs: &mut Exprs, model: &Model, system: &System, known: &Instructions) -> Result<Answer, Unclear> {
    let parts = known.names().into_iter().filter_map(|n| known.find(n)?.in_parts().map(|p| (p.apply, (n, p)))).collect();
    let standard = Instructions::standard().names().into_iter().map(String::from);
    let known = standard.chain(model.origins.keys().map(|id| exprs.get(*id).op.clone())).collect();
    let mut r = Reader { exprs, model, parts, values: HashMap::new(), known };
    for p in &system.program.instrs {
        if let Some(d) = r.line(p)? {
            return Ok(Answer::Different(d));
        }
    }
    let returned = r.read("return", &system.returns)?;
    if returned != model.returned {
        return r.first(system, returned).map(Answer::Different);
    }
    let ty = system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| v.name == system.returns).map(|v| &v.ty);
    Ok(ty.and_then(|ty| r.not_whole(ty)).map_or(Answer::Same, Answer::Different))
}

fn at(p: &Placed) -> InstrRef {
    InstrRef { section: None, binary: p.binary.clone(), id: p.instr.id.clone() }
}

impl Reader<'_> {
    fn read(&self, by: impl ToString, v: &ValueName) -> Result<Id, Unclear> {
        self.values.get(v).copied().ok_or_else(|| Unclear::Unread { at: by.to_string(), value: v.to_string() })
    }

    /// Notes what a line makes. Gives a difference only for an input that is not that of the model.
    fn line(&mut self, p: &Placed) -> Result<Option<Difference>, Unclear> {
        let i = &p.instr;
        let unknown = |what: String| Unclear::Unknown { at: at(p).to_string(), what };
        match i.op.kind() {
            Kind::Load { source, at: [] } => match self.load(source, &i.out.ty) {
                Ok(id) => {
                    self.values.insert(i.out.name.clone(), id);
                }
                Err(problem) => return Ok(Some(Difference { at: Some(at(p)), problem })),
            },
            _ if MOVES.contains(&i.op.mnemonic()) => {
                let id = self.read(at(p), &i.op.operands()[0].value)?;
                self.values.insert(i.out.name.clone(), id);
            }
            Kind::Compute(_) => {
                let reads = i.op.operands().iter().map(|o| self.read(at(p), &o.value)).collect::<Result<Vec<_>, _>>()?;
                let attrs = attrs(&i.op).ok_or_else(|| unknown("a rename with a condition".into()))?;
                for (result, o) in i.outs().enumerate() {
                    let e = Expr { op: i.op.mnemonic().into(), attrs: attrs.clone(), reads: reads.clone(), result, elem: o.ty.elem.to_string() };
                    let e = self.in_one(&i.op, &e).unwrap_or(e);
                    let id = self.exprs.add(e);
                    self.values.insert(o.name.clone(), id);
                }
            }
            _ => return Err(unknown(format!("what {} does to a whole value", i.op.mnemonic()))),
        }
        Ok(None)
    }

    /// `W@2` is entry 2 of the only axis that the input `W` of the model has and the line does not.
    fn load(&mut self, source: &ValueName, ty: &Type) -> Result<Id, Problem> {
        let name = source.base.as_str();
        let Some(i) = self.model.function.inputs.iter().find(|i| i.value.name == name) else {
            return Err(Problem::error(self.model.function.site.pos, format!("the system loads {source}, but the model has no input {name}")));
        };
        let v = &i.value;
        let size = |axis: &str, n: Option<usize>| n.or_else(|| self.model.flat.bounds.iter().find(|(a, _)| a == axis).map(|x| x.1));
        let mut want: Vec<(String, Option<usize>)> = v.axes.iter().map(|(a, n)| (a.clone(), size(a, *n))).collect();
        let have: Vec<(String, Option<usize>)> = ty.axes.iter().map(|a| (a.name.to_string(), a.size.actual().or(a.size.bound()))).collect();
        let whole = self.exprs.add(input(name, v.elem.to_string()));
        let mut id = whole;
        if let Some(Layer::Number(l)) = source.layer {
            let layer = want.iter().position(|(a, _)| !have.iter().any(|(b, _)| a == b));
            let Some(layer) = layer.map(|k| want.remove(k)).filter(|(_, n)| n.is_none_or(|n| l < n)) else {
                return Err(Problem::error(i.site.pos, format!("the system loads {source}, but the model has no entry {l} of {v}")));
            };
            id = self.exprs.add(select(whole, &layer.0, l, v.elem.to_string()));
        }
        if want != have || v.elem != ty.elem {
            return Err(Problem::error(i.site.pos, format!("the system loads {source} : {ty}, but the model has {v}")));
        }
        Ok(id)
    }

    /// The instruction that this one is the last part of, if it reads the sum that belongs to it.
    fn in_one(&self, op: &Op, e: &Expr) -> Option<Expr> {
        let (whole, parts) = self.parts.get(op.mnemonic())?;
        let (sum, reads) = e.reads.split_last()?;
        let s = self.exprs.get(*sum);
        // the axis, its size, which `moonlet check` looks at, and what the whole instruction has too
        let [axis, _, rest @ ..] = &e.attrs[..] else { return None };
        let fits = s.op == parts.sum && s.reads == reads && s.attrs == [axis.clone()];
        fits.then(|| Expr { op: whole.to_string(), attrs: [std::slice::from_ref(axis), rest].concat(), reads: reads.to_vec(), ..e.clone() })
    }

    /// The first line that the result needs and that makes something else than the model: an expression that the model does not have, or
    /// that of another name. All that it reads is in the model. An error if nothing says what the line computes.
    fn first(&self, s: &System, returned: Id) -> Result<Difference, Unclear> {
        let mut needed: HashSet<&ValueName> = HashSet::from([&s.returns]);
        for p in s.program.instrs.iter().rev() {
            if p.instr.outs().any(|o| needed.contains(&o.name)) {
                needed.extend(p.instr.reads());
            }
        }
        let sums: HashSet<&str> = self.parts.values().map(|(_, p)| p.sum).collect();
        let other = |o: &moonlet::Value, id: &Id| o.name != s.returns && self.model.named.get(&o.name.to_string()).is_some_and(|m| m != id);
        let new = |p: &&Placed| p.instr.outs().filter(|o| needed.contains(&o.name)).any(|o| {
            let id = &self.values[&o.name];
            !self.model.origins.contains_key(id) || other(o, id)
        });
        let mut lines = s.program.instrs.iter().filter(|p| !MOVES.contains(&p.instr.op.mnemonic())).filter(new);
        // the sum of an instruction in parts is not in the model, and its last part says whether it is right
        let line = lines.clone().find(|p| !sums.contains(p.instr.op.mnemonic())).or_else(|| lines.next());
        Ok(match line {
            Some(p) if !self.known.contains(p.instr.op.mnemonic()) => {
                let what = format!("what {} computes: the model does not have it, and its definition says only what becomes of the axes. It", p.instr.op.mnemonic());
                return Err(Unclear::Unknown { at: at(p).to_string(), what });
            }
            Some(p) => Difference { at: Some(at(p)), problem: self.explain(p, returned) },
            None => {
                let (a, b) = (self.name(returned), self.name(self.model.returned));
                Difference { at: None, problem: Problem::error(self.model.function.site.pos, format!("the system returns {}, which is {a} in the model, but the model returns {b}", s.returns)) }
            }
        })
    }

    fn name(&self, id: Id) -> &str {
        self.model.origins.get(&id).map_or("a value that the model does not have", |o| &o.name)
    }

    fn explain(&self, p: &Placed, returned: Id) -> Problem {
        let i = &p.instr;
        let (id, line) = (self.values[&i.out.name], format!("{}: {}", at(p), i.op));
        let Some((want, o)) = self.meant(i, id, returned) else {
            return Problem::error(Pos::NONE, format!("{line}: the model computes nothing like this"));
        };
        let (a, b) = (self.exprs.get(id), self.exprs.get(want));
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
        let calls = o.site.calls.to_vec();
        Problem { calls, ..Problem::error(o.site.pos, format!("{line} is not {} of the model: {}", o.name, why.join("; "))) }
    }

    /// The line of the model that has the name of the result; or the only one that reads the same or does the same with a part of it.
    fn meant(&self, i: &Instr, id: Id, returned: Id) -> Option<(Id, &Origin)> {
        let name = ValueName { suffix: vec![], ..i.out.name.clone() }.to_string();
        let named = if id == returned { Some(self.model.returned) } else { self.model.named.get(&name).copied() };
        let e = self.exprs.get(id);
        let near = || {
            let common = |x: &Id| self.exprs.get(*x).reads.iter().filter(|r| e.reads.contains(r)).count();
            self.model.origins.keys().copied().filter(|x| common(x) > 0).max_by_key(|x| (common(x), self.exprs.get(*x).op == e.op, std::cmp::Reverse(*x)))
        };
        let id = named.or_else(near)?;
        Some((id, self.model.origins.get(&id)?))
    }

    /// The right value, but in pieces or with its axes in another order.
    fn not_whole(&self, ty: &Type) -> Option<Difference> {
        let Value { axes, name, .. } = &self.model.result;
        let whole = ty.placement == moonlet::Placement::Full || matches!(&ty.placement, moonlet::Placement::Marks(m) if m.iter().all(|m| m.kind == moonlet::MarkKind::Replicated));
        let whole = whole && ty.axes.iter().all(|a| a.split.is_empty() && !a.size.is_padded());
        let ordered = ty.axes.iter().map(|a| a.name.as_str()).eq(axes.iter().map(|(a, _)| a.as_str()));
        let why = if !whole { "which is not whole" } else if !ordered { "which has its axes in another order" } else { return None };
        Some(Difference { at: None, problem: Problem::error(self.model.function.site.pos, format!("the system returns {name} as {ty}, {why}")) })
    }
}

fn some(names: &str) -> &str {
    if names.is_empty() { "nothing else" } else { names }
}

/// The attributes as [`crate::model`] writes them. `None` for a rename with a condition.
fn attrs(op: &Op) -> Option<Vec<String>> {
    Some(match op.attrs() {
        [Attr::Axes(over)] if op.mnemonic() == "matmul" => text(over),
        [Attr::Axis(axis)] if op.mnemonic() == "lookup" => vec![axis.to_string()],
        [Attr::Renaming { from, to, range: None }] => text(&[from, to]),
        [Attr::Renaming { .. }] => return None,
        [Attr::Unflatten { from, to }] => [from.to_string()].into_iter().chain(to.iter().map(|(a, n)| format!("{a}:{n}"))).collect(),
        [Attr::Flatten { from, to }] => [text(from), vec![to.to_string()]].concat(),
        _ => op.named_attrs().map(|(k, a)| format!("{k}={a}")).collect(),
    })
}

#[cfg(test)]
mod tests {
    use crate::{same, Answer};
    use moonlet::ops::Instructions;
    use moonlet::System;
    use test_case::test_case;

    const MODEL: &str = "f(x : {t:4, h:4}, w : {layer:2, h}):\n  return rmsnorm(x * w[layer=1], over=h)\n";

    /// The lines after the topology, of a system with two chips. Gives the message if it is different.
    fn found(load: &str, sum: &str, apply: &str) -> String {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:4, h:4/chip}} f32
  chip:ld2: load {load}
  chip:e1: mul x[t, h/chip], w@1[h/chip] → a : {{t:4, h:4/chip}} f32  after(chip:ld1, chip:ld2)
  chip:e2: sumsq {sum}[t, h/chip] over=h → s.p : {{t:4}} f32 +chip  after(chip:ld1, chip:e1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum → s : {{t:4}} f32 ^  after(chip:e2)
  chip:e3: rmsnorm_apply a[t, h/chip], s[t] over=h n=4 {apply} → y.s : {{t:4, h:4/chip}} f32  after(chip:e1, nvswitch:ar1)
  nvswitch:ag1: all_gather y.s group=chip axis=h order=[0 1] → y : {{t:4, h:4}} f32 ^  after(chip:e3)
  return y
");
        let model = moonlet_logical::flatten(&MODEL.parse().unwrap(), Default::default()).unwrap().0;
        match same(&model, "f", &System::parse("s", &text).unwrap_or_else(|e| panic!("{e}")), &Instructions::standard()).unwrap() {
            Answer::Same => String::new(),
            Answer::Different(d) => d.problem.message,
        }
    }

    const LOAD: &str = "w@1 ← ext → w@1 : {h:4/chip} f32";

    #[test_case(LOAD, "a", "eps=1e-5", ""; "both parts of an instruction")]
    #[test_case(LOAD, "x", "eps=1e-5", "it is rmsnorm_apply here and rmsnorm in the model"; "the sum of something else")]
    #[test_case(LOAD, "a", "eps=0.5", "over=h, eps=0.5 here"; "another number in the last part")]
    #[test_case("w@2 ← ext → w@1 : {h:4/chip} f32", "a", "eps=1e-5", "no entry 2 of w : {layer:2, h:4} f32"; "a layer that is not there")]
    #[test_case("w@1 ← ext → w@1 : {h:4/chip} f64", "a", "eps=1e-5", "but the model has w : {layer:2, h:4} f32"; "another element type")]
    #[test_case("w@1 ← ext → w@1 : {h:8/chip} f32", "a", "eps=1e-5", "but the model has w : {layer:2, h:4} f32"; "another size")]
    #[test_case("v@1 ← ext → w@1 : {h:4/chip} f32", "a", "eps=1e-5", "the model has no input v"; "an input that is not there")]
    fn what_is_found(load: &str, sum: &str, apply: &str, want: &str) {
        let message = found(load, sum, apply);
        assert!(message.contains(want) && message.is_empty() == want.is_empty(), "{message}");
    }

    /// `x` has the axis `t` that the line does not have, but another entry of another input is not what the model reads.
    #[test]
    fn another_input() {
        assert!(!found("x@1 ← ext → w@1 : {h:4/chip} f32", "a", "eps=1e-5").is_empty());
        assert!(!found("w@0 ← ext → w@1 : {h:4/chip} f32", "a", "eps=1e-5").is_empty());
    }
}
