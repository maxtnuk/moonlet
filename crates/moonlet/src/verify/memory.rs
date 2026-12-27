//! See SPEC-PROVISIONAL 5.

use crate::text::code::codes;
use super::{join, Checker, Rule, SystemFinding};
use crate::memory::{FilledBy, ACROSS};
use crate::near;
use crate::ops::{Instructions, Kind};
use crate::program::parts::Parts;
use crate::topology::{From, MemoryLine, Topology};
use crate::types::{Name, Operand, OperandAxis, Type, Value, ValueName};

impl Topology {
    /// `None` if the topology has no such memory, or no `memory` lines at all.
    pub(crate) fn holds(&self, ty: &Type) -> Option<&MemoryLine> {
        ty.memory.as_ref().map_or(self.default_memory(), |m| self.memory(m))
    }

    /// `None` for the default memory.
    pub(crate) fn elsewhere<'a>(&self, ty: &'a Type) -> Option<&'a Name> {
        ty.memory.as_ref().filter(|m| self.default_memory().is_none_or(|d| d.name != **m))
    }

    /// The `memory` line whose `from` joins the memories that two types are in, one way or the other. `None` also if both are in one memory.
    pub fn joins(&self, a: &Type, b: &Type) -> Option<(&MemoryLine, &From)> {
        let (a, b) = (self.holds(a)?, self.holds(b)?);
        [(a, b), (b, a)].into_iter().find_map(|(m, o)| Some((m, m.fed_by(o)?)))
    }

    fn not_there(&self, name: &Name) -> Option<String> {
        let Some(m) = self.memory(name) else {
            let have = if self.memories.is_empty() { "no memory lines".to_string() } else { codes(self.memories.iter().map(|m| &m.name)) };
            return Some(format!("`{name}` must be a memory of the topology, which has {have}"));
        };
        if m.kind.filled_by() == FilledBy::Hardware {
            return Some(format!("the hardware decides what is in `{name}`, a `{}`, so no line can say it", m.kind.name()));
        }
        m.from.is_none().then(|| format!("`{name}` is the default memory, so `in {name}` must be left out"))
    }

    /// `copy W[h/core, o] → W.s : … in scratch`.
    fn copied(&self, v: &ValueName, ty: &Type, to: &MemoryLine) -> String {
        let axes = ty.axes.iter().map(|a| OperandAxis { name: a.name.clone(), split: a.split.clone() }).collect();
        let memory = self.default_memory().is_none_or(|d| d.name != to.name).then(|| to.name.clone());
        format!("copy {} → {v}.s : {}", Operand { value: v.clone(), axes }, Type { memory, ..ty.clone() })
    }
}

impl MemoryLine {
    fn fed_by(&self, o: &MemoryLine) -> Option<&From> {
        self.from.as_ref().filter(|f| f.memory == o.name)
    }

    /// Whether one of the two has the other one in its `from`, so that values can go between them.
    fn joined(&self, o: &MemoryLine) -> bool {
        self.fed_by(o).is_some() || o.fed_by(self).is_some()
    }
}

impl<'a> Checker<'a> {
    /// ME1 · ME2 · ME3 · ME5.
    pub(super) fn memory(&mut self, i: usize) {
        let t = self.topology;
        let ins = &self.all[i].instr;
        let op = &ins.op;
        for o in ins.outs() {
            if let Some(why) = o.ty.memory.as_ref().and_then(|m| t.not_there(m)) {
                self.bad(i, Rule::ME1, format!("{why}: `{} : {}`", o.name, o.ty));
            }
        }
        // the value of a move is made by another program
        let read: Vec<(&ValueName, &Type)> = op.inputs().into_iter().filter_map(|v| Some((v, self.made(v)?))).collect();
        match op.kind() {
            Kind::Load { .. } | Kind::Collective(_) | Kind::Send { .. } | Kind::Move { .. } => {
                let all = read.iter().copied().chain(ins.outs().map(|o| (&o.name, &o.ty)));
                for (v, m) in all.filter_map(|(v, ty)| Some((v, t.elsewhere(ty)?))) {
                    let help = if read.iter().any(|(r, _)| *r == v) { format!("copy `{v}` to the default memory before, and read that") } else { "write the result to the default memory, and copy it after that".to_string() };
                    self.bad_with(i, Rule::ME5, format!("`{}` reads and writes only the default memory, but `{v}` is in `{m}`", op.mnemonic()), help);
                }
            }
            // LP4 compares what it carries
            Kind::Loop { .. } => {}
            Kind::Compute => {
                if op.computes("copy").is_some() && t.memories.is_empty() {
                    self.bad(i, Rule::ME2, "`copy` brings a value into another memory, but the topology has no memory lines".to_string());
                }
                // ME1 is about memories that are not there
                let places = |ty: &'a Type| t.holds(ty);
                let Some(from) = read.iter().map(|(v, ty)| Some((*v, *ty, places(ty)?))).collect::<Option<Vec<_>>>() else { return };
                let Some(to) = ins.outs().map(|o| Some((o, places(&o.ty)?))).collect::<Option<Vec<_>>>() else { return };
                self.computed(i, &from, &to);
            }
        }
    }

    /// ME2 · ME3: an instruction that one device computes, with the memories of what it reads and writes.
    fn computed(&mut self, i: usize, from: &[(&ValueName, &Type, &MemoryLine)], to: &[(&Value, &MemoryLine)]) {
        let op = &self.all[i].instr.op;
        let name = op.mnemonic();
        let line = self.topology.compute_line(name);
        if let Some(line) = line {
            for (v, ty, m) in from.iter().filter(|(_, _, m)| !line.memories.contains(&m.name)) {
                let near = line.memories.iter().filter_map(|n| self.topology.memory(n)).find(|n| n.joined(m));
                let detail = format!("`{name}` reads `{v}`, which is in `{}`, but the topology says: `{line}`", m.name);
                match near {
                    Some(n) => self.bad_with(i, Rule::ME3, detail, format!("copy it first: `{}`", self.topology.copied(v, ty, n))),
                    None => self.bad(i, Rule::ME3, detail),
                }
            }
            for (o, m) in to.iter().filter(|(_, m)| !line.memories.contains(&m.name)) {
                self.bad_with(i, Rule::ME3, format!("`{name}` writes `{}` to `{}`, but the topology says: `{line}`", o.name, m.name), "write it there, and copy it after that".to_string());
            }
        }
        let crosses = ACROSS.contains(&name);
        for (v, _, a) in from {
            for (o, b) in to {
                if name == "copy" && a.name == b.name {
                    self.bad(i, Rule::ME2, format!("`copy` brings a value into another memory, but `{v}` and `{}` are both in `{}`", o.name, a.name));
                } else if crosses && a.name != b.name && !a.joined(b) {
                    self.bad(i, Rule::ME2, format!("`{name}` can bring a value only into a memory that the topology joins with `from`, but `{v}` is in `{}` and `{}` in `{}`", a.name, o.name, b.name));
                }
            }
        }
        if !crosses && line.is_none() {
            let mut names: Vec<&Name> = from.iter().map(|f| &f.2.name).chain(to.iter().map(|t| &t.1.name)).collect();
            names.sort();
            names.dedup();
            if names.len() > 1 {
                self.bad(i, Rule::ME2, format!("only `copy`, `pad` and `trim` bring a value into another memory, but what `{name}` reads and writes is in `{}`", join(names)));
            }
        }
    }
}

impl Parts<'_> {
    /// The topology can be for other programs too, which define these instructions, so the names are only noted.
    pub(super) fn unknown_names(&self) -> Vec<SystemFinding> {
        let t = self.topology;
        if t.computes.is_empty() {
            return vec![];
        }
        let mut known = Instructions::standard().names();
        known.extend(self.ops.iter().map(|d| d.name()));
        // what the program that reads the file has added
        known.extend(self.parts.iter().flat_map(|p| p.program.every()).map(|p| p.instr.op.mnemonic()));
        // the title is the first line, and the compute lines are the last ones of the topology
        let first = t.to_string().lines().count() + 2 - t.computes.len();
        let names = t.computes.iter().enumerate().flat_map(|(k, c)| c.ops.iter().map(move |op| (first + k, op.as_str())));
        let note = |(line, op)| {
            let meant = near(op, known.iter().copied()).map_or(String::new(), |n| format!("; did you mean `{n}`?"));
            SystemFinding { rule: Rule::ME3, line, at: None, detail: format!("no instruction `{op}` is known here, so this line says nothing about it{meant}"), help: None }
        };
        names.filter(|(_, op)| !known.contains(op)).map(note).collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::sections::SystemFile;
    use test_case::test_case;

    /// `x` is in the default memory.
    #[test_case("x", "a" => Some(("l2".to_string(), Some("32".to_string()))); "from the default memory")]
    #[test_case("b", "a" => Some(("l1".to_string(), None)); "the other way round, and without a speed")]
    #[test_case("x", "b" => None; "not directly")]
    #[test_case("a", "a" => None; "one memory")]
    fn joins(one: &str, other: &str) -> Option<(String, Option<String>)> {
        let text = "topology\n  level chip device\n  level node = chip × 2  bus bw=1\n  memory hbm of chip  dram size=1GiB\n  memory l2 of chip  scratchpad size=1MiB  from hbm bw=32\n  memory l1 of chip  scratchpad size=1KiB  from l2\n\nprogram\n  chip:ld1: load x ← ext → x : {t:8} f32\n  chip:cp1: copy x[t] → a : {t:8} f32 in l2\n  chip:cp2: copy a[t] → b : {t:8} f32 in l1\n  return x\n";
        let file = SystemFile::parse("x", text).unwrap();
        let ty = |name: &str| &file.sections[0].program.instrs.iter().flat_map(|i| i.instr.outs()).find(|o| o.name.to_string() == name).unwrap().ty;
        file.topology.joins(ty(one), ty(other)).map(|(m, f)| (m.name.to_string(), f.bw.as_ref().map(|b| b.to_string())))
    }
}
