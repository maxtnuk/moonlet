//! Which lines of a placement the pieces and the groups of a system come from.
//!
//! ```text
//! rack.place.moonlet:6:   core: ffn
//! rack.system.moonlet:    ld3: load p.down ← ext → p.down : {ffn:32/core, hidden:16} f32 ^board
//! ```
//!
//! A system does not name the placement, and can be changed by hand or made from another one. So a line is given only if the placement
//! divides that axis of that input over exactly these digits. Which line does that is what the compiler knows of it
//! ([`Plan::divided_by`]). Everything else is said to have no line, and there is a warning if any input is divided in
//! another way.

use super::written::Written;
use super::Question;
use crate::error::Error;
use crate::text::{listed, some};
use crate::model::{Sources, TextFile};
use crate::why::trace::{Made, Start};
use crate::why::NAMED;
use moonlet::ops::Kind;
use moonlet::{Digit, Hop, Layer, Name, Section, System, SystemFile, Topology, Value, ValueName};
use moonlet_compile::Plan;
use moonlet_logical::Pos;
use moonlet_same::{Answer, Unclear};
use std::collections::BTreeMap;

/// A placement that fits the system: the model computes the same, and the devices are the same.
pub struct Origin<'a> {
    file: &'a TextFile,
    plan: Plan,
}

impl<'a> Origin<'a> {
    /// The second result are warnings. An error if the placement is of something else than the system, which must have no violations.
    pub fn of(sources: &'a Sources, file: &str, system: &SystemFile) -> Result<(Origin<'a>, Vec<String>), Error> {
        let written_out = if system.has_layers() { Some(system.clone().unroll_layers()?) } else { None };
        let system = written_out.as_ref().unwrap_or(system);
        let [Section { head: None, program, returns }] = &system.sections[..] else { return Err(Error::WhyPrograms) };
        let lines = Written::all(system);
        let system = System { topology: system.topology.clone(), ops: system.ops.clone(), program: program.clone(), returns: returns.clone() };
        let (flat, _) = sources.flat(false)?;
        let topology = sources.topology()?;
        let (plan, _) = sources.plan(&flat, &topology)?;
        let (here, there) = (levels(&system.topology)?, levels(&topology)?);
        if here != there {
            return Err(Error::WhyDevices { file: file.to_string(), here, topology: sources.topology.name.clone(), there });
        }
        let other = |why: String| Error::WhyOther { file: file.to_string(), placement: sources.file.name.clone(), why };
        let origin = Origin { file: &sources.file, plan };
        let differs = origin.differs(&lines).map(|d| format!("{file}: warning: this is not what {} makes: {d}", sources.file.name));
        let unclear = match sources.same(&flat, &system, &[]) {
            Ok(Answer::Same(_)) => None,
            Ok(Answer::Different(d)) => return Err(other(d.problem.show(&sources.logical.name, &sources.logical.text).trim_end().to_string())),
            Err(why) if why.is_broken() => return Err(other(why.to_string())),
            Err(why @ Unclear::Unproven(_)) => Some(format!("{file}: warning: it is not certain that this computes the model of {}: {why}", sources.file.name)),
            Err(why) => Some(format!("{file}: warning: this was not compared with the model of {}: {why}", sources.file.name)),
        };
        Ok((origin, differs.into_iter().chain(unclear).collect()))
    }

    /// The first input that is divided in another way, or whose entry for a layer is on other devices. Padding divides an input only after the `load`, so all values with its name are looked at.
    fn differs(&self, lines: &[Written]) -> Option<String> {
        let function = *self.plan.functions().first()?;
        let levels = self.plan.levels();
        for (input, ty) in self.plan.inputs(function)? {
            let own = lines.iter().map(|l| &l.placed.instr).filter(|i| matches!(i.op.kind(), Kind::Load { .. } | Kind::Compute));
            let own: Vec<&Value> = own.flat_map(|i| i.outs()).filter(|o| Plan::base(&o.name) == *input).collect();
            for a in &ty.axes {
                // the rounds of a loop are digits too
                let device = |d: &&Digit| levels.iter().any(|(l, _)| **l == d.level);
                let splits = own.iter().flat_map(|o| &o.ty.axes).filter(|x| x.name == a.name).map(|x| x.split.iter().filter(device).cloned().collect::<Vec<_>>());
                let changed = |s: &Vec<Digit>| self.plan.changed_by(input, &a.name, s).is_some();
                let here = splits.filter(|s| !s.is_empty()).find(|s| *s != a.split && !changed(s));
                let whole = here.is_none() && !own.iter().flat_map(|o| &o.ty.axes).any(|x| x.name == a.name && !x.split.is_empty());
                if !own.is_empty() && (here.is_some() || whole && !a.split.is_empty()) {
                    return Some(self.other(input, &a.name, &here.unwrap_or_default(), self.plan.divided_by(input, &a.name)));
                }
            }
        }
        let entry = |l: &Written| match (l.placed.instr.op.kind(), &l.placed.instr.id.layer) {
            (Kind::Load { .. }, Some(Layer::Number(n))) => self.elsewhere(&l.placed.instr.out, *n),
            _ => None,
        };
        lines.iter().find_map(entry)
    }

    /// Whether the placement has layer `n` on other devices than those that have its value `v`.
    fn elsewhere(&self, v: &Value, n: usize) -> Option<String> {
        let has = |all: Vec<String>| if all.is_empty() { "on all devices".to_string() } else { format!("on {}", all.join(" ")) };
        let here = has(v.ty.owner.iter().map(|c| c.to_string()).collect());
        let Some(b) = self.plan.blocks() else {
            return (!v.ty.owner.is_empty()).then(|| format!("{} is {here}, but no line of the placement divides layers", v.name));
        };
        let there = has(at(&b.over, &self.plan.group_of_layer(n)?));
        (here != there).then(|| format!("{} is {here}, but the placement has layer {n} {there}, in {}", v.name, self.line(b.line).unwrap_or_default()))
    }

    /// `x has pieces of ffn over chip, but the placement divides it over node, in m.place.moonlet:5: node: ffn`
    fn other(&self, value: &str, axis: &Name, here: &[Digit], there: Option<(Vec<Digit>, Pos)>) -> String {
        let here = if here.is_empty() { format!("{value} has all of {axis}") } else { format!("{value} has pieces of {axis} over {}", over(here)) };
        match there {
            Some((ds, at)) => format!("{here}, but the placement divides it over {}, in {}", over(&ds), self.line(at).unwrap_or_default()),
            None => format!("{here}, but no line of the placement divides it"),
        }
    }

    /// As in the errors of the compiler. `None` if the placement was not read from a text.
    fn line(&self, at: Pos) -> Option<String> {
        at.line(&self.file.text).map(|(n, line)| format!("{}:{n}: {line}", self.file.name))
    }
}

/// `board 2, core 4`
fn levels(t: &Topology) -> Result<String, Error> {
    Ok(t.levels()?.levels.iter().map(|l| format!("{} {}", l.name, l.count)).collect::<Vec<_>>().join(", "))
}

fn over(ds: &[Digit]) -> String {
    ds.iter().map(Digit::to_string).collect::<Vec<_>>().join("·")
}

/// `node:1 chip:0`
fn at(ds: &[Digit], group: &[usize]) -> Vec<String> {
    ds.iter().zip(group).map(|(d, g)| format!("{d}:{g}")).collect()
}

/// Adds what is not there yet.
fn add<T: PartialEq>(all: &mut Vec<T>, x: T) {
    if !all.contains(&x) {
        all.push(x);
    }
}

impl Question<'_> {
    /// The lines that divide what a digit was followed back to, in the order of the placement, and then what has none.
    pub(super) fn begins(&self, o: &Origin, made: &Made) -> Vec<String> {
        let (mut lines, mut other) = (BTreeMap::new(), vec![]);
        let mut none: Vec<(Name, Vec<String>)> = vec![];
        for (k, s) in &made.starts {
            let Some((v, axis, split)) = self.cut(*k, s) else {
                add(&mut other, format!("no line: the rules do not say where {} has it from", self.line(*k)));
                continue;
            };
            let name = Plan::base(v);
            if let Some(at) = o.plan.changed_by(&name, axis, &split) {
                lines.insert(at.byte(), at);
                continue;
            }
            match o.plan.divided_by(&name, axis) {
                // two positions are always equal, so it has to be the byte
                Some((ds, at)) if ds == split => _ = lines.insert(at.byte(), at),
                there @ Some(_) => add(&mut other, format!("no line: {}", o.other(&v.to_string(), axis, &split, there))),
                None => match none.iter_mut().find(|(a, _)| a == axis) {
                    Some((_, all)) => add(all, v.to_string()),
                    None => none.push((axis.clone(), vec![v.to_string()])),
                },
            }
        }
        let none = none.into_iter().map(|(a, all)| format!("no line of {} divides {a} of {}", o.file.name, listed(some(all, NAMED)).join(" ")));
        lines.into_values().filter_map(|at| o.line(at)).chain(none).chain(other).collect()
    }

    /// The value that is in pieces for the first time, or read so, and the digits of the devices that divide the axis there.
    fn cut<'s>(&'s self, k: usize, s: &'s Start) -> Option<(&'s ValueName, &'s Name, Vec<Digit>)> {
        let i = &self.lines.all[k].placed.instr;
        let (v, axis, split) = match s {
            Start::Loads(a) | Start::Makes(a) => (&i.out.name, a, &i.out.ty.axes.iter().find(|x| x.name == *a)?.split),
            Start::Cuts(a, v) => (v, a, &i.op.operands().iter().filter(|x| x.value == *v).flat_map(|x| &x.axes).find(|x| x.name == *a && !x.split.is_empty())?.split),
            Start::Unknown => return None,
        };
        Some((v, axis, split.iter().filter(|d| self.lines.rounds(k, d).is_none()).cloned().collect()))
    }

    /// The line that gives layers to groups of devices, if that is why these devices send something to each other.
    pub(super) fn groups(&self, o: &Origin, hops: &[Hop]) -> String {
        let Some(b) = o.plan.blocks() else { return format!("no line of {} divides layers", o.file.name) };
        let line = o.line(b.line).unwrap_or_default();
        if let Some(h) = hops.iter().find(|h| !b.over.contains(&h.digit)) {
            return format!("no line: the placement divides {} over {}, and not over {}, in {line}", b.axis, over(&b.over), h.digit);
        }
        let x = &self.placed().instr.op.operands()[0].value;
        let makers = self.lines.read_by(self.at, x).into_iter().map(|v| (v.line, true));
        let readers = self.lines.readers(self.lines.made_by(self.at)).map(|k| (k, false));
        let mut known = false;
        for (k, from) in makers.chain(readers) {
            // what belongs to no layer is where its layers are
            let Some(Layer::Number(n)) = self.lines.all[k].placed.instr.id.layer else { continue };
            let Some(group) = o.plan.group_of_layer(n) else { return format!("no line: {} has no layer {n}, in {line}", b.axis) };
            let there = |h: &Hop| b.over.iter().zip(&group).any(|(d, g)| *d == h.digit && *g == if from { h.from } else { h.to });
            if !hops.iter().all(there) {
                return format!("no line: {} is not where the placement has layer {n}, which is {}, in {line}", self.line(k), at(&b.over, &group).join(" "));
            }
            known = true;
        }
        if known { line } else { format!("no line: neither the line before nor those after say of which layer they are. Layers are divided in {line}") }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet_compile::{Context, Ir, Pipeline, Placement};
    use test_case::test_case;

    const MODEL: &str = "g(x : {t, h}, w : {h, f}, v : {f, h}):\n  return x *[h] w *[f] v\n\nm(x : {t:8, h:6}, w : {l:4, h, f:8}, v : {l, f, h}):\n  return repeat g over l (x ; w, v)\n";
    const TOPOLOGY: &str = "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 3  ib bw=50\n";

    fn sources(lines: &str) -> Sources {
        let text = format!("place m on G:\n{lines}");
        let file = |name: &str, text: &str| TextFile { name: name.into(), text: text.into() };
        Sources { placement: Placement::parse(&text).unwrap(), file: file("p", &text), logical: file("m", MODEL), topology: file("t", TOPOLOGY) }
    }

    fn compiled(lines: &str, loops: bool) -> SystemFile {
        let s = sources(lines);
        let cx = Context { loops, ..Context::new(s.placement.clone(), s.topology().unwrap()) };
        match Pipeline::standard().run(&cx, s.flat(false).unwrap().0, None).unwrap().ir {
            Ir::System(system) => system.into(),
            other => panic!("{other}"),
        }
    }

    #[test_case("  chip: f\n", "  chip: f\n" => ""; "the same")]
    #[test_case("  node: f\n", "  node: f\n" => ""; "with padding, which is after the load")]
    #[test_case("  x → node: t\n", "  x → node: t\n" => ""; "an input that is divided again")]
    #[test_case("  x → node: t\n", "" => "x has pieces of t over node, but no line of the placement divides it"; "an input that only the system divides again")]
    #[test_case("  node: l\n  chip: h\n", "  node: l\n  chip: h\n" => ""; "the same, with layers")]
    #[test_case("  chip: f\n", "  node: f\n" => "w has pieces of f over chip, but the placement divides it over node, in p:2: node: f"; "over other devices")]
    #[test_case("  chip: f\n", "  chip: f\n  node: t\n" => "x has all of t, but the placement divides it over node, in p:3: node: t"; "not divided")]
    #[test_case("  chip: f\n  node: t\n", "  chip: f\n" => "x has pieces of t over node, but no line of the placement divides it"; "divided too")]
    #[test_case("  node: l\n", "  node: l (2·1·1)\n" => "w@1 is on node:1, but the placement has layer 1 on node:0, in p:2: node: l (2·1·1)"; "layers on other devices")]
    #[test_case("  node: l\n", "  chip: h\n" => "x has all of h, but the placement divides it over chip, in p:2: chip: h"; "the axes come first")]
    #[test_case("  node: l\n", "" => "w@0 is on node:0, but no line of the placement divides layers"; "layers that are divided too")]
    #[test_case("", "  node: l\n" => "w@0 is on all devices, but the placement has layer 0 on node:0, in p:2: node: l"; "layers that are not divided")]
    fn what_another_placement_makes(system: &str, placement: &str) -> String {
        let sources = sources(placement);
        let said = [false, true].map(|loops| {
            let warnings = Origin::of(&sources, "s", &compiled(system, loops)).unwrap().1;
            assert!(warnings.len() <= 1, "{warnings:?}");
            warnings.concat().replace("s: warning: this is not what p makes: ", "")
        });
        assert_eq!(said[0], said[1]);
        let [said, _] = said;
        said
    }
}
