use crate::text::code::{code, codes};
use super::{join, same_set, Checker, Expected, InferredResult, Line, Rule, State, Stored};
use crate::ir::order::ReduceOrder;
use crate::ops::{runs, Kind, Participants};
use crate::text::print::After;
use crate::types::{Axis, Digit, InstrRef, Name, Placement, Type, Value, ValueName};

impl<'a> Checker<'a> {
    /// DT2 · DT4.
    pub(super) fn stored(&mut self, i: usize, ty: &Type, s: &State) {
        let (e, name) = (&ty.elem, ty.elem.dtype.name());
        match (&e.along, e.dtype.block_size()) {
            (Some(a), 1) => self.bad(i, Rule::DT2, format!("every cell of `{name}` is stored by itself, so it must be written without `({a})`: `{ty}`")),
            (None, n) if n > 1 => self.bad(i, Rule::DT2, format!("{n} cells of `{name}` share a scale, so the type must say along which axis, as in `{name}(<axis>)`: `{ty}`")),
            (Some(a), _) if s.axis(a).is_none() => self.bad(i, Rule::DT2, format!("`{a}`, along which cells of `{name}` share a scale, must be an axis of the value: `{ty}`")),
            _ => {}
        }
        if !s.partial.is_empty() && !e.dtype.supports_addition() {
            self.bad(i, Rule::DT4, format!("values of `{name}` cannot be added, so none can be a partial sum: `{ty}`"));
        }
    }

    /// DT5 · DT6.
    fn elem(&mut self, i: usize, want: &State, out: &Value) {
        let (found, state) = (&out.ty.elem, State::of(&out.ty));
        match &want.elem {
            Stored::As(elem) if elem != found => {
                let detail = format!("`{}` of these inputs gives `{elem}`, but the line says `{found}` for `{}`; only `convert` changes the element type", self.all[i].instr.op.mnemonic(), out.name);
                let help = repaired(&self.levels.digits(), want, &out.ty).map(|ty| format!("write `{} : {ty}`", out.name));
                self.report.violations.push(super::SystemFinding { help, ..self.finding(i, Rule::DT5, detail) });
            }
            Stored::AnyAddable if !found.dtype.supports_addition() => {
                let detail = format!("what is computed must have an element type whose values can be added, but `{}` is `{found}`; write another one, and convert the result", out.name);
                self.bad(i, Rule::DT5, detail);
            }
            Stored::Any if found.dtype.has_single_scale() && state.split().next().is_some() => {
                let detail = format!("all cells of `{}` share a scale, but devices that convert only a piece would each choose their own; convert the value before it is split: `{}`", found.dtype.name(), out.ty);
                self.bad(i, Rule::DT6, detail);
            }
            _ => {}
        }
    }

    /// See SPEC 3.2 – 3.4. Says for each result whether it has the state that the rules ask for, `None` if they leave it open.
    pub(super) fn op(&mut self, i: usize) -> Vec<Option<bool>> {
        let ins = &self.all[i].instr;
        if let Kind::Move { .. } = ins.op.kind() {
            return vec![]; // compared with the other program later
        }
        // if no instruction makes it, F7 has already said so
        let Some(made) = ins.op.inputs().into_iter().map(|v| self.made(v)).collect::<Option<Vec<_>>>() else { return vec![] };
        let cut = self.in_rounds(i, &made);
        let made: Vec<&Type> = cut.iter().zip(made).map(|(c, m)| c.as_ref().unwrap_or(m)).collect();
        let t = ins.op.infer_result(&made);
        let (expected, others) = (t.expected.clone(), t.more.clone());
        self.report(i, t);
        let got = State::of(&ins.out.ty);
        let rule = ins.op.def().result_rule();
        let want = match expected {
            Some(Expected::Outside(what)) => {
                self.note(i, Rule::Outside, format!("SPEC defines no state rule for {what}, so the state is not checked"));
                return vec![];
            }
            Some(Expected::Load) => {
                self.load(i, &got);
                return vec![];
            }
            None => None,
            Some(Expected::Stated { axes, elem }) => {
                let same = got.axes.iter().map(|a| &a.name).eq(&axes) && ins.out.ty.elem == elem && got.partial.is_empty();
                if !same {
                    let shape = format!("`{{{}}} {elem}`, split and padded in any way but no partial sum", axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", "));
                    self.gives(i, rule, &ins.out, &shape, None);
                }
                return vec![];
            }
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
            Some(Expected::Regrouped { state, read, made }) => Some(self.regrouped(i, state, read, &made, &got)),
            Some(Expected::Pad { state, may_split }) => Some(self.padded(i, state, &may_split, &got)),
        };
        if let (Some(_), Kind::Collective(c)) = (&want, ins.op.kind()) {
            self.ask(i, |line, t| c.check_program(line, t));
        }
        self.cut_loads(i);
        if let Some(want) = &want {
            self.owner(i, want, &got);
            self.elem(i, want, &ins.out);
        }
        self.more_results(i, &others, &got);
        let fits = |(want, out): (Option<&State>, &Value)| want.map(|w| w.same_shape(&State::of(&out.ty)) && same_set(&w.owner, &State::of(&out.ty).owner));
        let wants = std::iter::once(want.as_ref()).chain(others.iter().map(Some)).chain(std::iter::repeat(None));
        wants.zip(ins.outs()).map(fits).collect()
    }

    /// L11. How the axes `made` share the digits is what the line says, if they are the right ones in the right order. Gives the state with that.
    fn regrouped(&mut self, i: usize, mut state: State, read: Vec<Axis>, made: &[Name], got: &State) -> State {
        let rule = self.all[i].instr.op.def().result_rule();
        let new = |s: &State| -> Vec<Axis> { made.iter().filter_map(|n| s.axis(n).cloned()).collect() };
        let digits = |axes: Vec<Axis>| axes.into_iter().flat_map(|a| a.split).collect::<Vec<_>>();
        if digits(new(&state)) == digits(new(got)) {
            for a in state.axes.iter_mut().filter(|a| made.contains(&a.name)) {
                a.split = got.axis(&a.name).map(|o| o.split.clone()).unwrap_or_default();
            }
        }
        self.shape(i, rule, &state, got);
        for axes in [read, new(got)] {
            if let Err(e) = runs(&axes, &|d| self.count(d)) {
                self.bad(i, Rule::L11, format!("every device must have one run of the cells of `{}`: `{e}`", join(&axes)));
            }
        }
        state
    }

    /// PD5. Gives the state with the splits that the line says.
    fn padded(&mut self, i: usize, mut state: State, may_split: &[Name], got: &State) -> State {
        let rule = self.all[i].instr.op.def().result_rule();
        for a in &mut state.axes {
            let Some(o) = got.axis(&a.name).filter(|o| o.split != a.split) else { continue };
            if !may_split.contains(&a.name) {
                self.bad(i, Rule::PD5, format!("only a whole axis that is being padded can become split on this line: expected `{a}`, found `{o}`"));
            }
            a.split = o.split.clone();
        }
        self.shape(i, rule, &state, got);
        state
    }

    /// The results after the first. `others` is empty if the inputs do not say what they must be.
    fn more_results(&mut self, i: usize, others: &[State], got: &State) {
        let ins = &self.all[i].instr;
        let rule = ins.op.def().result_rule();
        for (k, o) in ins.more.iter().enumerate() {
            let other = State::of(&o.ty);
            if let Some(want) = others.get(k) {
                if !want.same_shape(&other) {
                    self.computes(i, rule, o, want);
                }
                self.elem(i, want, o);
            }
            if !same_set(&got.owner, &other.owner) {
                self.bad(i, Rule::O4, format!("all results of an instruction must be on the same devices: `{} : {}`, `{} : {}`", ins.out.name, ins.out.ty, o.name, o.ty));
            }
        }
    }

    /// The types of the operands of which each round reads one piece, as if they had been made so. `None` for the other operands.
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
                self.bad(i, Rule::N1, format!("`{}` is read cut as `{ty}`, where digit `{d}` appears twice", x.value));
            }
            *to = Some(ty);
        }
        all
    }

    fn report(&mut self, i: usize, t: InferredResult) {
        for r in t.broken {
            let Some(help) = r.help.or_else(|| self.known_help(i, r.rule, r.about.as_ref())) else {
                self.bad(i, r.rule, r.detail);
                continue;
            };
            if r.rule == Rule::O3 {
                self.bad_with(i, r.rule, r.detail, help);
                continue;
            }
            let at = r.about.and_then(|v| self.makers.get(&v)).map(|m| m[0]);
            let (by, or) = match at {
                None => (String::new(), String::new()),
                // what a load says is not computed, so it can be the wrong one of the two
                Some(m) if matches!(self.all[m].instr.op.kind(), Kind::Load { .. }) => (self.with_line(m), format!(", or correct `{}` if this line is right", self.at(m))),
                Some(m) => (self.with_line(m), String::new()),
            };
            let by = if by.is_empty() { by } else { format!(", by {by}") };
            self.bad_with(i, r.rule, r.detail + &by, help + &or);
        }
        t.open.into_iter().for_each(|r| self.note(i, r.rule, r.detail));
    }

    /// Reports what `check` finds, for conditions that an instruction brings itself.
    pub(super) fn ask(&mut self, i: usize, check: impl Fn(&Line, &mut InferredResult)) {
        let mut t = InferredResult::default();
        check(&Line { checker: self, at: i }, &mut t);
        self.report(i, t);
    }

    fn shape(&mut self, i: usize, rule: Rule, want: &State, got: &State) {
        if !want.same_shape(got) {
            self.computes(i, rule, &self.all[i].instr.out, want);
        }
    }

    /// Help for a broken rule that needs the levels, or the other lines.
    fn known_help(&self, i: usize, rule: Rule, about: Option<&ValueName>) -> Option<String> {
        let op = &self.all[i].instr.op;
        match rule {
            Rule::O3 => {
                let v = about?;
                let partial = State::of(self.made(v)?).partial;
                let whole = |r: &usize| self.all[*r].instr.op.reduce_order().is_some() && State::of(&self.all[*r].instr.out.ty).partial.is_empty();
                let sums: Vec<usize> = self.readers.get(v)?.iter().copied().filter(whole).collect();
                match sums[..] {
                    [sum] => {
                        let wait = if self.reaches(i, &[sum]) || self.reaches(sum, &[i]) { String::new() } else { format!(", and write `{}`", self.after_sum(i, v, self.at_home(sum))) };
                        Some(format!("read `{}`, the whole sum, in place of `{v}`{wait}", self.all[sum].instr.out.name))
                    }
                    // the rounds of a loop are no devices
                    [] if partial.iter().all(|d| self.round(&d.level).is_none()) => Some(match self.adding(v, &partial) {
                        Some((lines, sum, by)) => format!("nothing adds up `{v}`, so add {} before it. Then read `{sum}` in place of `{v}` here, and write `{}`", super::added(&lines), self.after_sum(i, v, by)),
                        None => format!("instead, read the result of {}", self.added_up(v, &partial)),
                    }),
                    _ => None,
                }
            }
            Rule::L6 | Rule::AG4 | Rule::AG5 | Rule::AA4 | Rule::AA5 | Rule::AR6 if op.stage().is_none() => {
                let Kind::Collective(c) = op.kind() else { return None };
                let inputs = op.inputs().into_iter().map(|x| self.made(x)).collect::<Option<Vec<_>>>()?;
                match c.participants(op, &inputs, &self.all[i].instr.out.ty) {
                    Participants::Pieces(digits) => {
                        let want: Vec<usize> = if digits.len() == 1 { (0..self.levels.product(&digits)?).collect() } else { self.levels.holders(op.level()?, &digits)? };
                        Some(format!("write `order=[{}]`", want.iter().map(|k: &usize| k.to_string()).collect::<Vec<_>>().join(" ")))
                    }
                    Participants::Digits(digits) if !digits.is_empty() => Some(format!("write `order={}`, or the same numbers in the order in which the parts are to be added", ReduceOrder::up(self.levels.product(&digits)?))),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The `after` of `i` if it reads what `sum` makes in place of `v`.
    fn after_sum(&self, i: usize, v: &ValueName, sum: InstrRef) -> String {
        let by = self.makers.get(v).map(|m| self.at_home(m[0]));
        let mut all = self.all[i].instr.after.clone();
        match all.iter().position(|r| Some(r) == by.as_ref()) {
            Some(k) => all[k] = sum,
            None => all.push(sum),
        }
        After(&all).to_string()
    }

    /// The inputs say the whole type of the result `o`, and the line says another one.
    fn computes(&mut self, i: usize, rule: Rule, o: &Value, want: &State) {
        let right = repaired(&self.levels.digits(), want, &o.ty);
        let shown = right.as_ref().map_or_else(|| code(want), code);
        self.gives(i, rule, o, &shown, right.map(|ty| format!("write `{} : {ty}`", o.name)));
    }

    fn gives(&mut self, i: usize, rule: Rule, o: &Value, right: &str, help: Option<String>) {
        let ins = &self.all[i].instr;
        let of = if ins.more.is_empty() { String::new() } else { format!(" for `{}`", o.name) };
        let detail = format!("`{}` of these inputs gives {right}{of}, but the line says `{}`", ins.op.mnemonic(), o.ty);
        self.report.violations.push(super::SystemFinding { help, ..self.finding(i, rule, detail) });
    }

    /// See SPEC-PROVISIONAL 6.3.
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
                    self.note(i, Rule::LD3, format!("`{}` was loaded whole and its axis `{}` is read cut as `/({})`; whether that is intended depends on the placement (SPEC-PROVISIONAL 6.3)", x.value, a.name, join(&r.split)));
                }
            }
        }
    }

    /// O4 and SD1. What is computed from a value with an owner can be held only by that owner.
    fn owner(&mut self, i: usize, want: &State, got: &State) {
        let op = &self.all[i].instr.op;
        let kept = want.owner.iter().all(|c| got.owner.contains(c));
        let extra = got.owner.iter().any(|c| !want.owner.contains(c));
        let show = |s: &State| if s.owner.is_empty() { "all devices".to_string() } else { codes(s.owner.iter().map(|c| format!("@{c}"))) };
        match op.kind() {
            Kind::Send { .. } if !kept || extra => self.bad(i, Rule::SD1, format!("the owner of the output must be {}, found {}", show(want), show(got))),
            _ if !kept => self.bad(i, Rule::O4, format!("the value read is held only by {}, so the output must have that owner too, found {}", show(want), show(got))),
            Kind::Collective(_) if extra => {
                self.bad(i, op.def().result_rule(), format!("the owner of the output must be that of the input, {}, found {}", show(want), show(got)))
            }
            _ => {}
        }
    }
}

/// `ty` with the axes, the sums and the element type of `want`, and the marks that go with them (N1) if `levels` are all digits of the levels.
/// What `want` does not say stays: the memory and the owner. `None` if that owner cannot stay, because the value is now divided over it.
pub(super) fn repaired(levels: &[Digit], want: &State, ty: &Type) -> Option<Type> {
    let elsewhere: Vec<Digit> = want.split().chain(ty.owner.iter().map(|c| &c.digit)).cloned().collect();
    let elem = if let Stored::As(e) = &want.elem { e.clone() } else { ty.elem.clone() };
    let right = Type { axes: want.axes.clone(), elem, placement: Placement::of(levels, &elsewhere, &want.partial), ..ty.clone() };
    State::of(&right).doubled().is_none().then_some(right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::System;
    use test_case::test_case;

    /// The rules that these lines break on 2 nodes of 2 chips. The last one makes the result.
    fn broken(lines: &str) -> String {
        let last = lines.lines().last().unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{lines}\n  return {result}\n");
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        r.violations.iter().map(|f| f.rule.to_string()).collect::<Vec<_>>().join(" ")
    }

    #[test_case("  chip:ld1: load x ← ext → x : {t:3} f64 ^" => ""; "with nothing special")]
    #[test_case("  chip:ld1: load x ← ext → x : {t:3▹4} f64 ^" => "L3"; "with padding and not split")]
    #[test_case("  chip:ld1: load x ← ext → x : {t:3▹4/chip} f64 ^node" => ""; "with padding")]
    #[test_case("  chip:ld1: load x ← ext → x : {t:4} f64 ^node +chip" => "LD2 RT4"; "as a partial sum")]
    #[test_case("  chip:ld1: load w ← ext → w : {t:4} f64 ^\n  chip:ld2: load x ← ext → x : {t:4} f64 ^  after(chip:ld1)" => "LD2"; "after another")]
    fn a_load(lines: &str) -> String {
        broken(lines)
    }

    #[test_case("^chip @node:1" => ""; "where it was sent")]
    #[test_case("^chip @node:0" => "SD1"; "where it was")]
    #[test_case("@node:1 @chip:0" => "SD1"; "on fewer devices")]
    fn what_is_sent_is_then(owner: &str) -> String {
        broken(&format!("  chip:ld1: load x ← ext → x : {{t:4}} f64 ^chip @node:0\n  ib:sd1: send x group=node from=0 to=1 → y : {{t:4}} f64 {owner}  after(chip:ld1)"))
    }

    #[test_case("^chip @node:0" => ""; "the devices that did it")]
    #[test_case("^" => "O4"; "all")]
    #[test_case("@node:0 @chip:1" => "AR2"; "fewer")]
    fn a_reduced_sum_is_on(owner: &str) -> String {
        broken(&format!("  chip:ld1: load x ← ext → x : {{t:4/chip}} f64 @node:0\n  chip:e1: sumsq x[t/chip] over=t → s.p : {{}} f64 +chip @node:0  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {{}} f64 {owner}  after(chip:e1)"))
    }

    /// What a line says, and what its inputs give. The levels are `node` and `chip`.
    #[test_case("{t:8} f32 ^", "{t:8} f32 +chip" => "{t:8} f32 ^node +chip"; "a sum")]
    #[test_case("{t:8} f32 ^chip ^node", "{t:8} f32 +chip" => "{t:8} f32 ^node +chip"; "only the mark of the sum is wrong")]
    #[test_case("{t:8/chip} f32 ^node", "{t:8} f32" => "{t:8} f32 ^"; "whole now")]
    #[test_case("{t:4} f32", "{t:8} f32" => "{t:8} f32 ^"; "no marks")]
    #[test_case("{t:4} f32 ^", "{t:8/i} f32 +j" => "{t:8/i} f32 ^ +j"; "loops are no levels")]
    #[test_case("{t:4} f32 ^ @node:1", "{t:8} f32" => "{t:8} f32 ^chip @node:1"; "the owner stays")]
    #[test_case("{t:4} f32 @node:1", "{t:8/node} f32" => "none"; "divided over the owner")]
    #[test_case("{t:4} f32 in scratch", "{t:8/chip} bf16 +node" => "{t:8/chip} bf16 +node in scratch"; "the memory stays")]
    fn repaired_types(says: &str, gives: &str) -> String {
        let levels = ["node", "chip"].map(|l| Digit::whole(&Name::new(l).unwrap()));
        repaired(&levels, &State::of(&gives.parse().unwrap()), &says.parse().unwrap()).map_or("none".to_string(), |ty| ty.to_string())
    }

    #[test_case("{t:8/(chip.a·chip.b)} f32", "{t:8/chip.a} f32" => "{t:8/chip.a} f32 ^chip.b"; "one digit of the level is used")]
    fn repaired_types_with_digits(says: &str, gives: &str) -> String {
        let one: Type = "{t:8/(chip.a·chip.b)} f32".parse().unwrap();
        repaired(&one.axes[0].split, &State::of(&gives.parse().unwrap()), &says.parse().unwrap()).unwrap().to_string()
    }
}
