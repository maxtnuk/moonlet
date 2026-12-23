//! Names, order, and who reads what.

use super::{Checker, Rule, State};
use std::collections::HashSet;

impl<'a> Checker<'a> {
    /// F3 · F4 · F5 · F7.
    pub(super) fn names(&mut self) {
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            let first = self.by_id[&(&self.all[i].binary, &ins.id)][0];
            if first != i {
                let line = self.lines[first];
                self.bad(i, Rule::F3, format!("instruction names must be unique, but line {line} has the same one"));
            } else if self.inside.as_ref().is_some_and(|n| n.ids.contains(&(&self.all[i].binary, &ins.id))) {
                self.bad(i, Rule::F3, "instruction names must be unique, but an instruction outside of the loop has the same one".to_string());
            }
            for (k, o) in ins.outs().enumerate() {
                let first = self.makers[&o.name][0];
                if first != i {
                    let other = self.at(first);
                    self.bad(i, Rule::F4, format!("value {} must be made by one instruction only, but {other} makes it too", o.name));
                } else if ins.outs().take(k).any(|p| p.name == o.name) {
                    self.bad(i, Rule::F4, format!("the results of an instruction must have different names: {}", o.name));
                } else if self.around(&o.name).is_some() {
                    self.bad(i, Rule::F4, format!("value {} must be made by one instruction only, but there is one with this name outside of the loop, or carried by it", o.name));
                }
            }
            for r in &ins.after {
                if let Some(why) = self.crosses(r) {
                    self.bad(i, Rule::LP6, why);
                } else if r.section.is_none() && !self.by_id.contains_key(&(&r.binary, &r.id)) {
                    self.bad(i, Rule::F5, format!("{r}, named in after, must exist"));
                }
            }
            for v in ins.op.inputs() {
                if self.made(v).is_none() && !self.hidden(i, v) {
                    self.bad(i, Rule::F7, format!("some instruction must make {v}, which is read here"));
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
                        self.bad(i, Rule::F6, format!("after leads back to this instruction through {at}; it must not form a cycle"));
                    }
                    Some(_) => {}
                }
            }
        }
        for i in 0..self.all.len() {
            for v in self.all[i].instr.reads() {
                let Some(m) = self.makers.get(v).cloned() else { continue };
                if !self.reaches(i, &m) {
                    let at = self.at(m[0]);
                    self.bad(i, Rule::F8, format!("{at}, which makes {v} read here, must be an ancestor through after"));
                }
            }
        }
    }

    /// Whether one of `goals` is an after ancestor of `i`. It is nearly always the direct parent, so no table of ancestors is built.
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

    /// Values nobody reads, and returned values that are split or padded (SPEC 6.2): there is no rule, so they are only noted.
    pub(super) fn unread(&mut self) {
        let returns = self.part.returns;
        for i in 0..self.all.len() {
            for name in self.all[i].instr.outs().map(|o| &o.name) {
                if !returns.contains(name) && !self.readers.contains_key(name) && !self.sent.contains(name) && !self.yields().contains(name) {
                    self.note(i, Rule::RT1, format!("{name} is neither read nor returned (SPEC 6.2)"));
                }
            }
        }
        for r in returns {
            let Some(&i) = self.makers.get(r).and_then(|m| m.first()) else { continue };
            let Some(out) = self.all[i].instr.outs().find(|o| o.name == *r) else { continue };
            let s = State::of(&out.ty);
            let padded = s.axes.iter().any(|a| a.size.is_padded());
            if s.split().next().is_some() || padded {
                self.note(i, Rule::RT2, format!("the returned value {} is not whole: {} (SPEC 6.2)", out.name, out.ty));
            }
        }
    }
}
