//! What an instruction makes, compared with its rules.

use super::{join, same_set, transfer, Checker, Expected, Line, Rule, State, Stored, Transfer};
use crate::ops::{runs, Attr, Fate, Kind};
use crate::types::{Axis, Name, Type, Value};
use std::collections::HashSet;

impl<'a> Checker<'a> {
    /// DT2 · DT4.
    pub(super) fn stored(&mut self, i: usize, ty: &Type, s: &State) {
        let (e, name) = (&ty.elem, ty.elem.dtype.name());
        match (&e.along, e.dtype.block()) {
            (Some(a), 1) => self.bad(i, Rule::DT2, format!("every cell of {name} is stored by itself, so it must be written without ({a}): {ty}")),
            (None, n) if n > 1 => self.bad(i, Rule::DT2, format!("{n} cells of {name} share a scale, so the type must say along which axis, as in {name}(<axis>): {ty}")),
            (Some(a), _) if s.axis(a).is_none() => self.bad(i, Rule::DT2, format!("{a}, along which cells of {name} share a scale, must be an axis of the value: {ty}")),
            _ => {}
        }
        if !s.partial.is_empty() && !e.dtype.adds() {
            self.bad(i, Rule::DT4, format!("values of {name} cannot be added, so none can be a partial sum: {ty}"));
        }
    }

    /// DT5 · DT6: how a result is stored.
    fn elem(&mut self, i: usize, want: &State, out: &Value) {
        let (found, state) = (&out.ty.elem, State::of(&out.ty));
        match &want.elem {
            Stored::As(want) if want != found => self.bad(i, Rule::DT5, format!("the element type of {} must be {want}, found {found}; only convert changes it", out.name)),
            Stored::Adds if !found.dtype.adds() => {
                let detail = format!("what is computed must have an element type whose values can be added, but {} is {found}; write another one, and convert the result", out.name);
                self.bad(i, Rule::DT5, detail);
            }
            Stored::Any if found.dtype.whole_scale() && state.split().next().is_some() => {
                let detail = format!("all cells of {} share a scale, but devices that convert only a piece would each choose their own; convert the value before it is split: {}", found.dtype.name(), out.ty);
                self.bad(i, Rule::DT6, detail);
            }
            _ => {}
        }
    }

    /// Meaning of instructions (3.2 – 3.4).
    pub(super) fn op(&mut self, i: usize) {
        let ins = &self.all[i].instr;
        if let Kind::Move { .. } = ins.op.kind() {
            return; // compared with the other program later
        }
        // if no instruction makes it, F7 has already said so
        let Some(made) = ins.op.inputs().into_iter().map(|v| self.made(v)).collect::<Option<Vec<_>>>() else { return };
        let cut = self.in_rounds(i, &made);
        let made: Vec<&Type> = cut.iter().zip(made).map(|(c, m)| c.as_ref().unwrap_or(m)).collect();
        let t = transfer(&ins.op, &made);
        let (expected, others) = (t.expected.clone(), t.more.clone());
        self.report(i, t);
        let got = State::of(&ins.out.ty);
        let rule = ins.op.def().output_rule();
        let want = match expected {
            Some(Expected::Outside(what)) => {
                self.note(i, Rule::Outside, format!("SPEC defines no state rule for {what}, so the state is not checked"));
                return;
            }
            Some(Expected::Load) => {
                self.load(i, &got);
                return;
            }
            None => None,
            Some(Expected::Exact(want)) => {
                self.shape(i, rule, &want, &got);
                Some(want)
            }
            Some(Expected::Stage { mid, last }) => {
                let more = same_set(&got.partial, &mid.partial);
                let want = if more { mid } else { last };
                self.shape(i, rule, &want, &got);
                Some(want)
            }
            Some(Expected::Regrouped { mut state, read, made }) => {
                let new = |s: &State| -> Vec<Axis> { made.iter().filter_map(|n| s.axis(n).cloned()).collect() };
                let digits = |axes: Vec<Axis>| axes.into_iter().flat_map(|a| a.split).collect::<Vec<_>>();
                if digits(new(&state)) == digits(new(&got)) {
                    for a in state.axes.iter_mut().filter(|a| made.contains(&a.name)) {
                        a.split = got.axis(&a.name).map(|o| o.split.clone()).unwrap_or_default();
                    }
                }
                self.shape(i, rule, &state, &got);
                for axes in [read, new(&got)] {
                    if let Err(e) = runs(&axes, &|d| self.count(d)) {
                        self.bad(i, Rule::L11, format!("every device must have one run of the cells of {}: {e}", join(&axes)));
                    }
                }
                Some(state)
            }
            Some(Expected::Pad { mut state, may_split }) => {
                for a in &mut state.axes {
                    let Some(o) = got.axis(&a.name).filter(|o| o.split != a.split) else { continue };
                    if !may_split.contains(&a.name) {
                        self.bad(i, Rule::PD5, format!("only a whole axis that is being padded can become split on this line: expected {a}, found {o}"));
                    }
                    a.split = o.split.clone();
                }
                self.shape(i, rule, &state, &got);
                Some(state)
            }
        };
        if let (Some(_), Kind::Collective(c)) = (&want, ins.op.kind()) {
            self.ask(i, |line, t| c.check(line, t));
        }
        self.cut_loads(i);
        self.pad_values(i, &made, &got);
        if let Some(want) = want {
            self.owner(i, &want, &got);
            self.elem(i, &want, &ins.out);
        }
        // the results after the first; nothing is known if the inputs do not say what they must be
        for (k, o) in ins.more.iter().enumerate() {
            let other = State::of(&o.ty);
            if let Some(want) = others.get(k) {
                if !want.same_shape(&other) {
                    self.bad(i, rule, format!("the result {} must be {want}, found {}", o.name, o.ty));
                }
                self.elem(i, want, o);
            }
            self.pad_values(i, &made, &other);
            if !same_set(&got.owner, &other.owner) {
                self.bad(i, Rule::O4, format!("all results of an instruction must be on the same devices: {} : {}, {} : {}", ins.out.name, ins.out.ty, o.name, o.ty));
            }
        }
    }

    /// The operands that are read in smaller pieces, one in each round, as if they had been made so. `None` for the others.
    fn in_rounds(&mut self, i: usize, made: &[&Type]) -> Vec<Option<Type>> {
        let op = &self.all[i].instr.op;
        let mut all = vec![None; made.len()];
        for ((x, ty), to) in op.written_axes().iter().zip(made).zip(&mut all) {
            if !x.axes.iter().zip(&ty.axes).any(|(r, a)| !a.split.is_empty() && self.cut_by_rounds(a, r)) {
                continue;
            }
            let mut ty = Type::clone(ty);
            for (r, a) in x.axes.iter().zip(&mut ty.axes) {
                if self.cut_by_rounds(a, r) {
                    a.split = r.split.clone();
                }
            }
            if let Some(d) = State::of(&ty).doubled() {
                self.bad(i, Rule::N1, format!("{} is read cut as {ty}, where digit {d} appears twice", x.value));
            }
            *to = Some(ty);
        }
        all
    }

    fn report(&mut self, i: usize, t: Transfer) {
        t.broken.into_iter().for_each(|r| self.bad(i, r.rule, r.detail));
        t.open.into_iter().for_each(|r| self.note(i, r.rule, r.detail));
    }

    /// Lets an instruction check conditions of its own.
    pub(super) fn ask(&mut self, i: usize, check: impl Fn(&Line, &mut Transfer)) {
        let mut t = Transfer::default();
        check(&Line { checker: self, at: i }, &mut t);
        self.report(i, t);
    }

    fn shape(&mut self, i: usize, rule: Rule, want: &State, got: &State) {
        if !want.same_shape(got) {
            self.bad(i, rule, format!("the output must be {want}, found {}", self.all[i].instr.out.ty));
        }
    }

    /// LD1 · LD2.
    fn load(&mut self, i: usize, got: &State) {
        let ins = &self.all[i].instr;
        if let Kind::Load { source, .. } = ins.op.kind() && *source != ins.out.name {
            self.bad(i, Rule::LD1, format!("the output must have the name of the input, {source}, found {}", ins.out.name));
        }
        let padded = got.axes.iter().any(|a| a.size.is_padded());
        if !got.partial.is_empty() || padded || !ins.after.is_empty() {
            self.bad(i, Rule::LD2, format!("a load has no partial sum, padding or after: {}", ins.out.ty));
        }
    }

    /// Cutting a value that was loaded whole (SPEC 6.3).
    fn cut_loads(&mut self, i: usize) {
        for x in self.all[i].instr.op.written_axes() {
            let Some(m) = self.maker(&x.value) else { continue };
            if !matches!(m.op.kind(), Kind::Load { .. }) {
                continue;
            }
            for (r, a) in x.axes.iter().zip(&m.out.ty.axes) {
                // to read one piece after the other takes nothing from other devices
                let devices = r.split.iter().any(|d| self.round(&d.level).is_none());
                if r.name == a.name && a.split.is_empty() && devices {
                    self.note(i, Rule::LD3, format!("{} was loaded whole and its axis {} is read cut as /({}); whether that is intended depends on the placement (SPEC 6.3)", x.value, a.name, join(&r.split)));
                }
            }
        }
    }

    /// N6 · PD3 · PD4. `pad` is the only instruction that makes padding.
    fn pad_values(&mut self, i: usize, made: &[&Type], got: &State) {
        let op = &self.all[i].instr.op;
        let pads = op.computes("pad").and_then(|c| Some((c.axis("axis").ok()?, c.number("value").ok()?)));
        for a in &got.axes {
            let Some(value) = a.size.fill() else { continue };
            if let Some((_, v)) = pads.filter(|(axis, _)| a.name == **axis) {
                if v != value {
                    self.bad(i, Rule::PD3, format!("the padding value in the type must equal value={v}, found {a}"));
                }
                continue;
            }
            let from = match op.attrs() {
                [Attr::Renaming { from, to, .. }] if a.name == *to => std::slice::from_ref(from),
                [Attr::Unflatten { from, to }] if to.iter().any(|(n, _)| a.name == *n) => std::slice::from_ref(from),
                [Attr::Flatten { from, to }] if a.name == *to => from,
                _ => std::slice::from_ref(&a.name),
            };
            let read: Vec<u64> = made
                .iter()
                .flat_map(|t| &t.axes)
                .filter(|b| from.contains(&b.name))
                .filter_map(|b| b.size.fill())
                .collect();
            if !read.is_empty() && !read.contains(&value) {
                self.bad(i, Rule::N6, format!("the padding value must stay {{{}}} as in the value read, found {a}", read[0]));
            }
        }
        if let Some((axis, value)) = pads && value != 0 {
            if let Some(why) = self.summed(i, axis) {
                self.bad(i, Rule::PD4, format!("axis {axis} {why}, so its padding value must be 0, the identity of the sum, found {value}"));
            } else {
                self.note(i, Rule::PD4, format!("the padding value of axis {axis} is {value}, and the axis is never summed; whether cells that are thrown away must also be 0 is undecided (SPEC 6.5)"));
            }
        }
    }

    /// Whether an axis of the value made by `i` is summed away somewhere (following renames). What other programs do with it is not followed.
    fn summed(&self, i: usize, axis: &Name) -> Option<&'static str> {
        let mut stack = vec![(i, axis.clone())];
        let mut seen: HashSet<_> = stack.iter().cloned().collect();
        while let Some((m, axis)) = stack.pop() {
            let outs = self.all[m].instr.outs().map(|o| &o.name);
            if outs.clone().any(|v| self.sent.contains(v)) {
                return Some("goes to another program, where it may be summed");
            }
            if outs.clone().any(|v| self.yields().contains(v)) {
                return Some("is yielded by a loop, after which it may be summed");
            }
            for (v, &r) in outs.flat_map(|v| self.readers.get(v).into_iter().flatten().map(move |r| (v, r))) {
                let mut next = vec![];
                let op = &self.all[r].instr.op;
                match op.kind() {
                    Kind::Compute(c) => {
                        for k in op.operands().iter().enumerate().filter(|(_, o)| o.value == *v).map(|(k, _)| k) {
                            match c.fate(op, k, &axis) {
                                Fate::Summed => return Some("is summed later"),
                                Fate::Dropped => {}
                                Fate::Stays(name) => next.push(name),
                            }
                        }
                    }
                    Kind::Loop { .. } => return Some("goes into a loop, where it may be summed"),
                    _ => next.push(axis.clone()),
                }
                for next in next {
                    if seen.insert((r, next.clone())) {
                        stack.push((r, next));
                    }
                }
            }
        }
        None
    }

    /// O4 and SD1. What is computed from a value with an owner can be held only by that owner.
    fn owner(&mut self, i: usize, want: &State, got: &State) {
        let op = &self.all[i].instr.op;
        let kept = want.owner.iter().all(|c| got.owner.contains(c));
        let extra = got.owner.iter().any(|c| !want.owner.contains(c));
        let show = |s: &State| if s.owner.is_empty() { "all devices".to_string() } else { join(s.owner.iter().map(|c| format!("@{c}"))) };
        match op.kind() {
            Kind::Send { .. } if !kept || extra => self.bad(i, Rule::SD1, format!("the owner of the output must be {}, found {}", show(want), show(got))),
            _ if !kept => self.bad(i, Rule::O4, format!("the value read is held only by {}, so the output must have that owner too, found {}", show(want), show(got))),
            Kind::Collective(_) if extra => {
                self.bad(i, op.def().output_rule(), format!("the owner of the output must be that of the input, {}, found {}", show(want), show(got)))
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::verify::verify_system;
    use crate::System;
    use test_case::test_case;

    /// The rules that these lines break on 2 nodes of 2 chips. The last one makes the result.
    fn broken(lines: &str) -> String {
        let last = lines.lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{lines}\n  return {result}\n");
        let r = verify_system(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        r.violations.iter().map(|f| f.rule.to_string()).collect::<Vec<_>>().join(" ")
    }

    #[test_case("  chip:ld1: load x ← ext → x : {t:3} f64 ^" => ""; "with nothing special")]
    #[test_case("  chip:ld1: load x ← ext → x : {t:3▹4{0}} f64 ^" => "LD2"; "with padding")]
    #[test_case("  chip:ld1: load x ← ext → x : {t:4} f64 +chip" => "LD2 RT4"; "as a partial sum")]
    #[test_case("  chip:ld1: load w ← ext → w : {t:4} f64 ^\n  chip:ld2: load x ← ext → x : {t:4} f64 ^  after(chip:ld1)" => "LD2"; "after another")]
    fn a_load(lines: &str) -> String {
        broken(lines)
    }

    /// `x` has two padded axes, filled with 1 and 2. What becomes of `h` has the 1, whatever its name is now.
    #[test_case("rename x[h, b, c] h→a", "{a:14▹16{1}, b:2, c:3▹4{2}}" => ""; "renamed")]
    #[test_case("rename x[h, b, c] h→a", "{a:14▹16{2}, b:2, c:3▹4{2}}" => "N6"; "renamed, with the number of the other")]
    #[test_case("unflatten x[h, b, c] h→a:7,d:2", "{a:7▹8{1}, d:2, b:2, c:3▹4{2}}" => ""; "taken apart")]
    #[test_case("unflatten x[h, b, c] h→a:7,d:2", "{a:7▹8{2}, d:2, b:2, c:3▹4{2}}" => "N6"; "taken apart, with the number of the other")]
    #[test_case("flatten x[h, b, c] h,b→a", "{a:28▹32{1}, c:3▹4{2}}" => ""; "put together")]
    #[test_case("flatten x[h, b, c] h,b→a", "{a:28▹32{2}, c:3▹4{2}}" => "N6"; "put together, with the number of the other")]
    fn padding_keeps_its_number(op: &str, ty: &str) -> String {
        broken(&format!(
            "  chip:ld1: load w ← ext → w : {{h:14, b:2, c:3}} f64 ^
  chip:pd1: pad w axis=h 14→16 value=1 → v : {{h:14▹16{{1}}, b:2, c:3}} f64 ^  after(chip:ld1)
  chip:pd2: pad v axis=c 3→4 value=2 → x : {{h:14▹16{{1}}, b:2, c:3▹4{{2}}}} f64 ^  after(chip:pd1)
  chip:e1: {op} → y : {ty} f64 ^  after(chip:pd2)"
        ))
    }

    #[test_case("@node:1" => ""; "where it was sent")]
    #[test_case("@node:0" => "SD1"; "where it was")]
    #[test_case("@node:1 @chip:0" => "SD1"; "on fewer devices")]
    fn what_is_sent_is_then(owner: &str) -> String {
        broken(&format!("  chip:ld1: load x ← ext → x : {{t:4}} f64 @node:0\n  ib:sd1: send x group=node from=0 to=1 → y : {{t:4}} f64 {owner}  after(chip:ld1)"))
    }

    #[test_case("@node:0" => ""; "the devices that did it")]
    #[test_case("^" => "O4"; "all")]
    #[test_case("@node:0 @chip:1" => "AR2"; "fewer")]
    fn a_reduced_sum_is_on(owner: &str) -> String {
        broken(&format!("  chip:ld1: load x ← ext → x : {{t:4/chip}} f64 @node:0\n  chip:e1: sumsq x[t/chip] over=t → s.p : {{}} f64 +chip @node:0  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum → s : {{}} f64 {owner}  after(chip:e1)"))
    }
}
