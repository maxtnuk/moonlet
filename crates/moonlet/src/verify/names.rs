use super::{Checker, Rule};
use crate::ops::Kind;
use crate::text::near::near;
use crate::text::print::After;
use crate::types::{InstrRef, ValueName};
use std::collections::HashSet;

impl<'a> Checker<'a> {
    /// F3 · F4 · F5 · F7.
    pub(super) fn names(&mut self) {
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            let first = self.by_id[&(&self.all[i].binary, &ins.id)][0];
            if first != i {
                let line = self.lines[first];
                let detail = format!("instruction names must be unique, but line {line} has the same one");
                if self.all[first] == self.all[i] {
                    self.bad_with(i, Rule::F3, detail, "leave out this line: it is the same as that one".to_string());
                } else {
                    self.bad(i, Rule::F3, detail);
                }
            } else if self.inside.as_ref().is_some_and(|n| n.ids.contains(&(&self.all[i].binary, &ins.id))) {
                self.bad(i, Rule::F3, "instruction names must be unique, but an instruction outside of the loop has the same one".to_string());
            }
            for (k, o) in ins.outs().enumerate() {
                let first = self.makers[&o.name][0];
                if first != i {
                    let other = self.at(first);
                    self.bad(i, Rule::F4, format!("value `{}` must be made by one instruction only, but `{other}` makes it too", o.name));
                } else if ins.outs().take(k).any(|p| p.name == o.name) {
                    self.bad(i, Rule::F4, format!("the results of an instruction must have different names: `{}`", o.name));
                } else if self.around(&o.name).is_some() {
                    self.bad(i, Rule::F4, format!("value `{}` must be made by one instruction only, but there is one with this name outside of the loop, or carried by it", o.name));
                }
            }
            for r in &ins.after {
                if let Some(why) = self.crosses(r) {
                    self.bad_with(i, Rule::LP6, why.0, why.1);
                } else if r.section.is_none() && !self.by_id.contains_key(&(&r.binary, &r.id)) {
                    // with another binary, it can be the line itself that is wrong (L5)
                    let moved = self.unawaited(i).into_iter().find(|m| self.all[*m].instr.id == r.id);
                    let but = moved.map_or(String::new(), |m| format!(", but there is `{}`", self.with_line(m)));
                    let detail = format!("there is no `{r}`, which is named in `after`{but}");
                    match self.meant(i, r).or_else(|| self.waits(i, r)).or_else(|| self.gone(i, r)) {
                        Some(help) => self.bad_with(i, Rule::F5, detail, help),
                        None => self.bad(i, Rule::F5, detail),
                    }
                }
            }
            for v in ins.op.inputs() {
                if self.made(v).is_none() && !self.hidden(i, v) {
                    let detail = format!("no instruction makes `{v}`, which is read here");
                    match self.read_as(i, v) {
                        Some(help) => self.bad_with(i, Rule::F7, detail, help),
                        None => self.bad(i, Rule::F7, detail),
                    }
                }
            }
        }
    }

    /// F6 · F8.
    pub(super) fn order(&mut self) {
        // 0 not seen, 1 in progress, 2 done
        let mut seen = vec![0u8; self.all.len()];
        for root in 0..self.all.len() {
            if seen[root] != 0 {
                continue;
            }
            seen[root] = 1;
            let mut stack = vec![(root, self.after(root).collect::<Vec<_>>())];
            while let Some((i, todo)) = stack.last_mut() {
                let i = *i;
                match todo.pop() {
                    None => {
                        seen[i] = 2;
                        stack.pop();
                    }
                    Some(p) if seen[p] == 0 => {
                        seen[p] = 1;
                        stack.push((p, self.after(p).collect()));
                    }
                    Some(p) if seen[p] == 1 => {
                        let at = self.at(p);
                        self.bad(i, Rule::F6, format!("`after` leads back to this instruction through `{at}`; it must not form a cycle"));
                    }
                    Some(_) => {}
                }
            }
        }
        for i in 0..self.all.len() {
            for v in self.all[i].instr.reads() {
                let Some(m) = self.makers.get(v).cloned() else { continue };
                if !self.reaches(i, &m) {
                    let detail = format!("this line reads `{v}`, but does not wait for `{}`, which makes it", self.at(m[0]));
                    match self.waiting(i) {
                        Some(help) => self.bad_with(i, Rule::F8, detail, help),
                        None => self.bad(i, Rule::F8, detail),
                    }
                }
            }
        }
    }

    /// The instructions that make what `i` reads, and that it does not wait for.
    fn unawaited(&self, i: usize) -> Vec<usize> {
        let mut all = vec![];
        for m in self.all[i].instr.reads().into_iter().filter_map(|v| self.makers.get(v)) {
            if !self.reaches(i, m) && !all.contains(&m[0]) {
                all.push(m[0]);
            }
        }
        all
    }

    /// What `i` means with `r`, which does not exist. A name that only looks like it can be that of any other line.
    fn meant(&self, i: usize, r: &InstrRef) -> Option<String> {
        let ins = &self.all[i].instr;
        let missing = ins.after.iter().filter(|r| r.section.is_none() && !self.by_id.contains_key(&(&r.binary, &r.id))).count();
        let [m] = self.unawaited(i)[..] else { return None };
        // the other line can be the one with the wrong binary (L5)
        if missing != 1 || self.all[m].instr.id == r.id {
            return None;
        }
        let v = ins.reads().into_iter().find(|v| self.all[m].instr.outs().any(|o| o.name == **v))?;
        Some(format!("write `{}` in place of `{r}`: it makes `{v}`, which is read here", self.at_home(m)))
    }

    /// The `after` of `i` without the names that do not exist, and with what it reads and does not wait for. Said once, at the first of these names.
    fn waits(&self, i: usize, r: &InstrRef) -> Option<String> {
        let ins = &self.all[i].instr;
        let need = self.unawaited(i);
        // a `move` waits for a line of another program, and of which line a wrong name was meant cannot be said if something that is read does not
        // exist either
        if matches!(ins.op.kind(), Kind::Move { .. }) || need.iter().any(|m| *m == i || self.reaches(*m, &[i])) || ins.reads().into_iter().any(|v| self.made(v).is_none()) {
            return None;
        }
        let there = |r: &InstrRef| r.section.is_some() || self.by_id.contains_key(&(&r.binary, &r.id));
        let more = need.iter().map(|m| self.at_home(*m));
        if ins.after.iter().find(|r| !there(r)) != Some(r) {
            return None;
        }
        let all: Vec<InstrRef> = ins.after.iter().filter(|r| there(r)).cloned().chain(more).collect();
        let write = if all.is_empty() { "leave out `after(…)`".to_string() } else { format!("write `{}`", After(&all)) };
        Some(format!("{write}: the line reads nothing else that another one makes"))
    }

    /// For a line that was taken away: `r` and what it made are both read here. If other lines make something that nobody reads, the names can be
    /// wrong instead, and with a loop the value can be there inside of it (LP2).
    fn gone(&self, i: usize, r: &InstrRef) -> Option<String> {
        let ins = &self.all[i].instr;
        let names = ins.after.iter().filter(|r| r.section.is_none() && !self.by_id.contains_key(&(&r.binary, &r.id))).count();
        let mut values = ins.reads();
        values.retain(|v| self.made(v).is_none());
        values.dedup();
        let [v] = values[..] else { return None };
        let unread = self.all.iter().enumerate().filter(|(k, _)| *k != i).flat_map(|(_, p)| p.instr.outs()).any(|o| self.unused(&o.name));
        if names != 1 || unread || matches!(ins.op.kind(), Kind::Move { .. }) || self.inside.is_some() || self.all.iter().any(|p| matches!(p.instr.op.kind(), Kind::Loop { .. })) {
            return None;
        }
        Some(format!("add a line `{r}` that makes `{v}`: it is read here, and no line makes it"))
    }

    /// What `i` means with `v`, which does not exist: what a line makes for which it waits and of which it reads nothing, or a name like it.
    /// If these are two values, either can be meant.
    fn read_as(&self, i: usize, v: &ValueName) -> Option<String> {
        match (self.awaited(i), self.like(v)) {
            (Some((o, _)), Some(like)) if o.to_string() != like => None,
            (Some((o, m)), _) => Some(format!("write `{o}` in place of `{v}`: `{}` makes it, for which this line waits", self.at_home(m))),
            (None, _) => self.unread_like(v),
        }
    }

    fn awaited(&self, i: usize) -> Option<(&'a ValueName, usize)> {
        let ins = &self.all[i].instr;
        let reads = ins.reads();
        if reads.iter().filter(|r| !self.makers.contains_key(*r) && self.around(r).is_none()).count() != 1 {
            return None;
        }
        let mut idle = self.after(i).filter(|m| !self.all[*m].instr.outs().any(|o| reads.contains(&&o.name)));
        let (m, None) = (idle.next()?, idle.next()) else { return None };
        // which of several results is not clear
        let [o] = self.all[m].instr.outs().collect::<Vec<_>>()[..] else { return None };
        Some((&o.name, m))
    }

    /// Of the values that nothing reads, the one whose name is like `v`.
    pub(super) fn unread_like(&self, v: &ValueName) -> Option<String> {
        self.like(v).map(|like| format!("did you mean `{like}`? Nothing reads it"))
    }

    fn like(&self, v: &ValueName) -> Option<String> {
        let name = v.to_string();
        let free: Vec<String> = self.all.iter().flat_map(|p| p.instr.outs()).filter(|o| self.unused(&o.name)).map(|o| o.name.to_string()).collect();
        let like = near(&name, free.iter().map(|s| s.as_str()))?;
        // a second one would make it a guess
        let other = near(&name, free.iter().map(|s| s.as_str()).filter(|s| *s != like));
        other.is_none().then(|| like.to_string())
    }

    /// The whole `after` of `i`. `None` if that would make a cycle.
    fn waiting(&self, i: usize) -> Option<String> {
        let need = self.unawaited(i);
        if need.iter().any(|m| *m == i || self.reaches(*m, &[i])) {
            return None;
        }
        let ins = &self.all[i].instr;
        let read: Vec<InstrRef> = ins.reads().into_iter().filter_map(|v| self.makers.get(v)).map(|m| self.at_home(m[0])).collect();
        let need: Vec<InstrRef> = need.iter().map(|m| self.at_home(*m)).collect();
        Some(format!("write `{}`", After(&ins.waiting_for(&need, &read))))
    }

    /// Instruction `i`, as lines of the same program name it: without the name of the program.
    pub(super) fn at_home(&self, i: usize) -> InstrRef {
        InstrRef { section: None, ..self.at(i) }
    }

    /// `chip:ld2 (line 7)`
    pub(super) fn with_line(&self, i: usize) -> String {
        format!("`{}` (line {})", self.at(i), self.lines[i])
    }

    fn unused(&self, name: &ValueName) -> bool {
        !self.part.returns.contains(name) && !self.readers.contains_key(name) && !self.sent.contains(name) && !self.yields().contains(name)
    }

    /// It is nearly always the direct parent, so no table of ancestors is built.
    pub(super) fn reaches(&self, i: usize, goals: &[usize]) -> bool {
        if self.after(i).any(|p| goals.contains(&p)) {
            return true;
        }
        let mut stack: Vec<_> = self.after(i).collect();
        let mut seen: HashSet<_> = stack.iter().copied().collect();
        while let Some(p) = stack.pop() {
            if goals.contains(&p) {
                return true;
            }
            stack.extend(self.after(p).filter(|q| seen.insert(*q)));
        }
        false
    }

    /// There is no rule (SPEC-PROVISIONAL 6.2), so values that nobody reads and returned values with padded cells are only noted.
    pub(super) fn unread(&mut self) {
        let returns = self.part.returns;
        for i in 0..self.all.len() {
            for name in self.all[i].instr.outs().map(|o| &o.name) {
                if self.unused(name) {
                    self.note(i, Rule::RT1, format!("`{name}` is neither read nor returned (SPEC-PROVISIONAL 6.2)"));
                }
            }
        }
        for r in returns {
            let Some(&i) = self.makers.get(r).and_then(|m| m.first()) else { continue };
            let Some(out) = self.all[i].instr.outs().find(|o| o.name == *r) else { continue };
            if out.ty.is_padded() {
                self.note(i, Rule::RT2, format!("the returned value `{}` has padded cells: `{}` (SPEC-PROVISIONAL 6.2)", out.name, out.ty));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::System;
    use test_case::test_case;

    const LOADS: &str = "  chip:ld1: load x ← ext → x : {t:8} f32 ^\n  chip:ld2: load w ← ext → w : {t:8} f32 ^\n";

    /// Without its `after`, the `move` would wait for nothing.
    #[test]
    fn a_wrong_name_of_a_line_of_another_program() {
        let text = include_str!("../../tests/corpus/sections/prep-train.system.moonlet").replace("after(prep/cpu:m1)", "after(chip:zz1)");
        let found = crate::SystemFile::parse("t", &text).unwrap().verify().unwrap().violations;
        assert_eq!((found[0].rule, &found[0].help), (crate::verify::Rule::F5, &None));
    }

    /// The first violation, with its help.
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld1)", "" => "F8 this line reads `w`, but does not wait for `chip:ld2`, which makes it / write `after(chip:ld1, chip:ld2)`"; "one is left out")]
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld2)", "" => "F8 this line reads `x`, but does not wait for `chip:ld1`, which makes it / write `after(chip:ld1, chip:ld2)`"; "in the order in which they are read")]
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld9)", "" => "F5 there is no `chip:ld9`, which is named in `after` / write `chip:ld2` in place of `chip:ld9`: it makes `w`, which is read here"; "a wrong name")]
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld8, chip:ld9)", "" => "F5 there is no `chip:ld8`, which is named in `after` / write `after(chip:ld1, chip:ld2)`: the line reads nothing else that another one makes"; "two wrong names")]
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld8, chip:ld9)", "" => "F5 there is no `chip:ld8`, which is named in `after` / write `after(chip:ld1, chip:ld2)`: the line reads nothing else that another one makes"; "two wrong names for one line")]
    #[test_case("silu x[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld9)", "" => "F5 there is no `chip:ld9`, which is named in `after` / write `after(chip:ld1)`: the line reads nothing else that another one makes"; "it waits for all that it reads")]
    #[test_case("silu x[t] → y : {t:8} f32 ^  after(chip:ld2, chip:ld8, chip:ld9)", "" => "F5 there is no `chip:ld8`, which is named in `after` / write `after(chip:ld2, chip:ld1)`: the line reads nothing else that another one makes"; "a line of which it reads nothing stays")]
    #[test_case("add x[t], v[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld9)", "" => "F5 there is no `chip:ld9`, which is named in `after`"; "what it reads is not there either, and nothing reads w")]
    #[test_case("add x[t], v[t] → u : {t:8} f32 ^  after(chip:ld1, chip:ld9)", "  chip:e2: add u[t], w[t] → y : {t:8} f32 ^  after(chip:e1, chip:ld2)\n" => "F5 there is no `chip:ld9`, which is named in `after` / add a line `chip:ld9` that makes `v`: it is read here, and no line makes it"; "a line is not there")]
    #[test_case("add x[t], w[t] → y : {t:8} f32 ^  after(chip:ld1, nvswitch:ld2)", "" => "F5 there is no `nvswitch:ld2`, which is named in `after`, but there is ``chip:ld2` (line 7)` / write `after(chip:ld1, chip:ld2)`: the line reads nothing else that another one makes"; "another binary")]
    #[test_case("add x[t], v[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld2)", "" => "F7 no instruction makes `v`, which is read here / write `w` in place of `v`: `chip:ld2` makes it, for which this line waits"; "what it waits for")]
    #[test_case("add x[t], v[t] → y : {t:8} f32 ^  after(chip:ld1)", "" => "F7 no instruction makes `v`, which is read here"; "nothing like it")]
    #[test_case("add u[t], v[t] → y : {t:8} f32 ^  after(chip:ld1)", "" => "F7 no instruction makes `u`, which is read here"; "two names for one value")]
    #[test_case("silu v[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld2)", "" => "F7 no instruction makes `v`, which is read here"; "it waits for two lines more")]
    #[test_case("add x[t], wide[t] → y : {t:8} f32 ^  after(chip:ld1, chip:ld2)", "  chip:e2: silu x[t] → wider : {t:8} f32 ^  after(chip:ld1)\n" => "F7 no instruction makes `wide`, which is read here"; "it waits for one value, and another has a name like it")]
    #[test_case("add x[t], wide[t] → y : {t:8} f32 ^  after(chip:ld1)", "  chip:e2: silu x[t] → wider : {t:8} f32 ^  after(chip:ld1)\n" => "F7 no instruction makes `wide`, which is read here / did you mean `wider`? Nothing reads it"; "a value that nothing reads")]
    #[test_case("add x[t], wide[t] → y : {t:8} f32 ^  after(chip:ld1)", "  chip:e2: silu x[t] → wider : {t:8} f32 ^  after(chip:ld1)\n  chip:e3: silu x[t] → wide2 : {t:8} f32 ^  after(chip:ld1)\n" => "F7 no instruction makes `wide`, which is read here"; "two of them")]
    fn first(line: &str, more: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{LOADS}  chip:e1: {line}\n{more}  return y\n");
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        let f = &r.violations[0];
        format!("{} {}{}", f.rule, f.detail, f.help.as_ref().map_or(String::new(), |h| format!(" / {h}")))
    }
}
