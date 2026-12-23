//! Device program → Rust source.

use crate::bounds::{nums, spans, Bounded, Formulas, Num, Span};
use crate::emitters::{Emitter, Emitters, Site, Writer};
use crate::{Error, Refused, Sources};
use moonlet::ops::{self, Instructions, Kind};
use moonlet::{dtype, Axis, InstrRef, ReduceOp, Size, SystemFile, Type, Value, ValueName};
use moonlet_cpu::{pad_cells, trim_cells};
use moonlet_runtime::{block, fill_value, input_name, last_uses, moved, unsupported, whole_shape, Compute, Unsupported};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, Step, Values, PLAN, PROGRAM};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Display;

/// Names that a value cannot have in the source: what the source uses itself, and the keywords of Rust. Inside the block of an
/// instruction there are more names, but there all values are read before the first of them is defined.
const TAKEN: &str = "at block d device drop group id main lines \
    round row Call Device Err Error Format None Ok Option PROGRAM Program Reason ReduceOp Result Some String Tensor Transport \
    Self abstract as async await become box break const continue crate do dyn else enum extern false final fn for gen if impl in let loop macro \
    match mod move mut override priv pub ref return self static struct super trait true try type typeof union unsafe unsized use \
    virtual where while yield";

/// Writes the source of every program of a folder that `moonlet split` wrote. Checks the folder like [`moonlet_split::join`].
/// If there are instructions that cannot be built, the error lists all of them.
pub fn sources(files: &Files) -> Result<Sources, Error> {
    sources_with(files, &Emitters::standard())
}

/// Like [`sources`], with the instructions that `emitters` knows.
pub fn sources_with(files: &Files, emitters: &Emitters) -> Result<Sources, Error> {
    sources_from(files, emitters, &ops::known())
}

/// Like [`sources_with`], with another table of instructions than the default one.
pub fn sources_from(files: &Files, emitters: &Emitters, known: &Instructions) -> Result<Sources, Error> {
    let text = moonlet_split::join_with(files, known)?;
    let system = SystemFile::parse_with(moonlet_split::SYSTEM, &text, known)?;
    // one program returns a value (RT3)
    let made = |s: &moonlet::Section| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| Some(&v.name) == s.returns.as_ref()).cloned();
    let returns = system.sections.iter().find_map(made).ok_or(Error::NothingReturned)?;
    let plan = RunPlan::parse(PLAN, &files[PLAN])?;
    let mut programs: BTreeMap<String, (DeviceProgram, Vec<usize>)> = BTreeMap::new();
    for line in &plan.devices {
        let name = line.program.to_string();
        if !programs.contains_key(&name) {
            let file = format!("{name}{PROGRAM}");
            programs.insert(name.clone(), (DeviceProgram::parse_with(&file, &files[&file], known)?, vec![]));
        }
        programs.get_mut(&name).expect("just inserted").1.push(line.device);
    }
    let bounded = Bounded::of(programs.values().map(|(p, _)| p))?;
    let mut versions = BTreeMap::new();
    for (name, (p, _)) in &programs {
        versions.insert(name, bounded.versions(p)?);
    }
    let mut refused = vec![];
    for (name, (p, runs)) in &programs {
        // devices with the same program differ in their numbers only, but a group can be impossible for one of them alone
        let mut seen = HashSet::new();
        // what the sizes change is only a number in the reason, so each line is there once
        let all = versions[name].iter().rev().flat_map(|p| runs.iter().flat_map(|d| unsupported(p, *d, emitters)));
        let all = loops(p).chain(given_sizes(p, emitters)).chain(all).filter(|line| seen.insert(if bounded.is_empty() { line.to_string() } else { line.line.to_string() }));
        refused.extend(all.map(|line| Refused { program: name.clone(), line }));
    }
    if !refused.is_empty() {
        return Err(Error::Unsupported { lines: refused });
    }
    let source = |(name, (p, runs)): (&String, &(DeviceProgram, Vec<usize>))| {
        let text = Emit::new(p, &versions[name], &bounded, runs, emitters).file(name, plan.devices.len(), &returns).map_err(|e| Error::Program { program: name.clone(), reason: e.into() })?;
        Ok::<_, Error>((name.clone(), text))
    };
    Ok(Sources { system: Fingerprint::of(&text), programs: programs.iter().map(source).collect::<Result<_, _>>()? })
}

/// The loops, which have no source yet.
fn loops(p: &DeviceProgram) -> impl Iterator<Item = Unsupported> {
    let loops = p.steps.iter().filter(|s| matches!(s.placed.instr.op.kind(), Kind::Loop { .. }));
    loops.map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::Loop.into() })
}

/// The lines with an axis whose size is known only when the program starts, for which somebody else writes the code.
fn given_sizes(p: &DeviceProgram, emitters: &Emitters) -> Vec<Unsupported> {
    let bounded = |ty: &Type| ty.axes.iter().any(|a| a.size.bound().is_some());
    let values = p.values();
    let given = |s: &&Step| {
        let i = &s.placed.instr;
        let writer = match i.op.kind() {
            Kind::Compute(_) => emitters.computed(&i.op),
            Kind::Collective(_) => emitters.collective(&i.op),
            _ => return false,
        };
        matches!(writer, Ok(Writer::Given(_))) && (i.outs().any(|v| bounded(&v.ty)) || i.op.inputs().into_iter().filter_map(|v| values.get(v)).any(|v| bounded(&v.ty)))
    };
    p.steps.iter().filter(given).map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::GivenSizes.into() }).collect()
}

/// What is the same for groups of devices: the devices, and their common value.
pub(crate) type Cases<T> = Vec<(Vec<usize>, T)>;

/// The operands, by their numbers, of which a device reads only some cells.
type Cuts = Vec<(usize, Cases<Vec<Span>>)>;

/// A program with the table of its values, since every line is looked at for every device.
pub(crate) struct Version<'a> {
    program: &'a DeviceProgram,
    values: Values<'a>,
}

impl<'a> Version<'a> {
    fn new(program: &'a DeviceProgram) -> Version<'a> {
        Version { program, values: program.values() }
    }

    pub(crate) fn compute(&self, s: &'a Step, device: usize) -> Result<Compute<'a>, Error> {
        Ok(Compute::with(self.program, s, device, &self.values)?)
    }

    fn local_shape(&self, ty: &Type) -> Result<Vec<usize>, Error> {
        Ok(self.program.machine.local_shape(ty)?)
    }
}

pub(crate) struct Emit<'a> {
    program: &'a DeviceProgram,
    /// Those of `program`.
    values: Values<'a>,
    /// The program with several sizes for the axes with an upper bound.
    versions: Vec<Version<'a>>,
    bounded: &'a Bounded,
    pub(crate) formulas: Formulas<'a>,
    /// The number of the line that is written.
    at: usize,
    emitters: &'a Emitters,
    /// The devices that run the program.
    runs: &'a [usize],
    names: HashMap<&'a ValueName, String>,
    text: String,
    /// Whether the source uses the number of the device.
    numbered: bool,
}

impl<'a> Emit<'a> {
    fn new(program: &'a DeviceProgram, versions: &'a [DeviceProgram], bounded: &'a Bounded, runs: &'a [usize], emitters: &'a Emitters) -> Emit<'a> {
        // the output of a line of another program is not on this device
        let own = program.steps.iter().filter(|s| s.section == program.section);
        let names = names(own.flat_map(|s| s.placed.instr.outs()).map(|o| &o.name), bounded.names());
        Emit { program, values: program.values(), versions: versions.iter().map(Version::new).collect(), bounded, formulas: Formulas::new(bounded), at: 0, emitters, runs, names, text: String::new(), numbered: false }
    }

    fn file(mut self, name: &str, devices: usize, returns: &Value) -> Result<String, Error> {
        let p = self.program;
        let mut last: HashMap<usize, Vec<&ValueName>> = HashMap::new();
        last_uses(p).into_iter().for_each(|(v, k)| last.entry(k).or_default().push(v));
        for (k, s) in p.steps.iter().enumerate() {
            self.at = k;
            let of = s.section.iter().filter(|_| s.section != p.section).map(|n| format!("{n}/")).collect::<String>();
            self.line(1, &format!("// {of}{s}"));
            self.step(s)?;
            // in the order of the program, so that the source is always the same
            let mut done: Vec<_> = last.get(&k).into_iter().flatten().filter_map(|v| self.names.get(*v)).cloned().collect();
            if matches!(s.placed.instr.op.kind(), Kind::Send { .. }) && !s.receives {
                done.retain(|v| *v != self.names[&s.placed.instr.out.name]); // the sender does not have what it sends under the new name
            }
            done.sort();
            done.iter().for_each(|v| self.line(1, &format!("drop({v});")));
            self.text.push('\n');
        }
        let result = p.returns.as_ref().map_or("None".to_string(), |v| format!("Some({})", self.names[v]));
        self.line(1, &format!("Ok({result})"));

        let mut loads = vec![];
        for s in &p.steps {
            if let Kind::Load { source, .. } = s.placed.instr.op.kind() {
                loads.push(format!("({:?}, &{:?})", input_name(p, source), most(&s.placed.instr.out.ty)?));
            }
        }
        let has = |what: &str| self.text.contains(what);
        let uses: Vec<_> = [("Bounds", !self.bounded.is_empty()), ("Call", has("&Call {")), ("Device", true), ("Error", true), ("Format", has("Format::")), ("Program", true), ("Reason", has(", Reason> {")), ("ReduceOp", has("ReduceOp::")), ("Tensor", true), ("Transport", has("dyn Transport"))]
            .into_iter()
            .filter(|u| u.1)
            .map(|u| u.0)
            .chain(has("map_err(at(").then_some("at"))
            .chain(has("id: &id(").then_some("id"))
            .chain(has(" = round(").then_some("round"))
            .chain(has("= row(").then_some("row"))
            .collect();
        let number = if self.numbered { "    let device = d.number;\n\n" } else { "" };
        let sizes = self.formulas.definitions();
        let (main, table) = if self.bounded.is_empty() { ("main(&PROGRAM, lines)", String::new()) } else { ("main_sized(&PROGRAM, &SIZES, lines)", format!("\n{}", self.bounded.table())) };
        let d = if p.steps.is_empty() { "_" } else { "d" };
        Ok(format!(
            "//! {name}{PROGRAM}, for {} of {devices} devices. Generated by moonlet build; not meant to be edited.
//!
//! A comment with a line of the IR precedes the code for it. Values are dense arrays in row-major order.

// values keep their names from the IR
#![allow(non_snake_case)]
// indices show which cells are meant, and lists which devices
#![allow(clippy::needless_range_loop, clippy::manual_range_patterns)]

use moonlet_device::{{{}}};

static PROGRAM: Program = Program {{
    source: \"{}\",
    devices: {devices},
    runs: &{:?},
    loads: &[{}],
    returns: \"{}\",
    stored: \"{}\",
}};
{table}
fn main() -> std::process::ExitCode {{
    moonlet_device::{main}
}}

fn lines({d}: &mut Device) -> Result<Option<Tensor>, Error> {{
{number}{sizes}{}}}
",
            self.runs.len(),
            uses.join(", "),
            p.source,
            self.runs,
            loads.join(", "),
            returns.name,
            returns.ty.elem,
            self.text,
        ))
    }

    pub(crate) fn line(&mut self, indent: usize, text: &str) {
        self.text.push_str(&"    ".repeat(indent));
        self.text.push_str(text);
        self.text.push('\n');
    }

    /// Evaluates `f` for every device that runs the program, and puts equal results together.
    pub(crate) fn cases<T: PartialEq>(&self, f: impl Fn(usize) -> Result<T, Error>) -> Result<Cases<T>, Error> {
        let mut all: Cases<T> = vec![];
        for d in self.runs {
            let x = f(*d)?;
            match all.iter_mut().find(|c| c.1 == x) {
                Some(c) => c.0.push(*d),
                None => all.push((vec![*d], x)),
            }
        }
        Ok(all)
    }

    /// Defines `pattern` as a value that depends on the device.
    pub(crate) fn choose(&mut self, indent: usize, pattern: &str, cases: &Cases<String>) {
        if let [(_, one)] = &cases[..] {
            return self.line(indent, &format!("let {pattern} = {one};"));
        }
        self.numbered = true;
        self.line(indent, &format!("let {pattern} = match device {{"));
        for (devices, x) in cases {
            let devices: Vec<_> = devices.iter().map(|d| d.to_string()).collect();
            self.line(indent + 1, &format!("{} => {x},", devices.join(" | ")));
        }
        self.line(indent + 1, "_ => unreachable!(\"main checks the number\"),");
        self.line(indent, "};");
    }

    /// Works something out for every version of the program, from the line that is written.
    pub(crate) fn versions<T>(&self, f: impl Fn(&Version<'a>, &'a Step) -> Result<T, Error>) -> Result<Vec<T>, Error> {
        self.versions.iter().map(|p| f(p, &p.program.steps[self.at])).collect()
    }

    /// The shapes that the results of the line have on a device.
    fn made(&self) -> Result<Vec<Vec<Num>>, Error> {
        let outs = self.program.steps[self.at].placed.instr.outs().count();
        (0..outs).map(|k| Ok(nums(&self.versions(|p, s| p.local_shape(&s.placed.instr.outs().nth(k).expect("the versions have the same results").ty))?))).collect()
    }

    fn shape_of(&self, v: &ValueName) -> Result<Vec<Num>, Error> {
        let of = |p: &Version| p.local_shape(&p.values.get(v).ok_or_else(|| moonlet_split::Error::NotMade { value: v.clone() })?.ty);
        Ok(nums(&self.versions(|p, _| of(p))?))
    }

    /// The cases as text.
    pub(crate) fn texts<T>(&self, cases: Cases<T>, text: impl Fn(&Formulas, &T) -> Result<String, Error>) -> Result<Cases<String>, Error> {
        cases.into_iter().map(|(d, x)| Ok((d, text(&self.formulas, &x)?))).collect()
    }

    fn step(&mut self, s: &'a Step) -> Result<(), Error> {
        let (op, out) = (&s.placed.instr.op, &s.placed.instr.out);
        if let (Kind::Move { x, .. }, false) = (op.kind(), s.receives) {
            return self.give(s, x);
        }
        let (id, y, shape) = (s.id(), self.names[&out.name].clone(), self.made()?.swap_remove(0));
        let fits = |made: &[Num]| fits(&id, made, &shape);
        match op.kind() {
            Kind::Load { source, .. } => {
                let cases = self.cases(|d| Ok(spans(&self.versions(|p, s| Ok(block(&p.program.machine, &s.placed.instr.out.ty, p.program.local(d)?)?))?)))?;
                for (_, b) in &cases {
                    fits(&lens(b))?;
                }
                self.choose(1, "block", &self.texts(cases, |f, b| f.block(b))?);
                let whole = self.formulas.list(&nums(&self.versions(|_, s| Ok(whole_shape(&s.placed.instr.out.ty)?))?))?;
                self.line(1, &format!("let {y} = d.load({:?}, &{whole}, &block, \"{}\").map_err(at(\"{id}\"))?;", input_name(self.program, source), out.ty.elem));
            }
            Kind::Compute(_) => {
                match self.emitters.computed(op)? {
                    Writer::Own(_, write) => write(self, s)?,
                    Writer::Given(e) => self.given(s, &**e)?,
                }
                self.round(s);
            }
            Kind::Collective(_) => match self.emitters.collective(op)? {
                Writer::Own(_, write) => write(self, s)?, // the transport rounds sums
                Writer::Given(e) => {
                    self.given(s, &**e)?;
                    self.round(s);
                }
            },
            Kind::Loop { .. } => return Err(Error::Loop),
            Kind::Send { x, .. } | Kind::Move { x, .. } => {
                let ends = self.groups(s)?;
                fits(&if s.receives { shape.clone() } else { self.shape_of(x)? })?;
                self.choose(1, "group", &strings(ends, |g| format!("{g:?}")));
                let (call, shape) = (self.call(s), self.formulas.list(&shape)?);
                match s.receives {
                    true => self.line(1, &format!("let {y} = d.net.recv({call}, &{shape}).map_err(at(\"{id}\"))?;")),
                    false => self.line(1, &format!("d.net.send({call}, &{}).map_err(at(\"{id}\"))?;", self.names[x])),
                }
            }
        }
        Ok(())
    }

    /// Rounds the results to their element types, as the interpreter does.
    fn round(&mut self, s: &Step) {
        for o in s.placed.instr.outs().filter(|o| o.ty.elem != dtype::f64()) {
            let y = self.names[&o.name].clone();
            self.line(1, &format!("let {y} = round({y}, \"{}\").map_err(at(\"{}\"))?;", o.ty.elem, s.id()));
        }
    }

    /// The type of what a line sends.
    fn sent(&self, s: &'a Step) -> &'a Type {
        let i = &s.placed.instr;
        // a line of another program sends what it makes
        i.op.inputs().first().filter(|_| matches!(i.op.kind(), Kind::Collective(_))).and_then(|v| self.values.get(v)).map_or(&i.out.ty, |v| &v.ty)
    }

    /// The sending side of a `move`: every receiver gets its block of the whole value.
    fn give(&mut self, s: &Step, x: &ValueName) -> Result<(), Error> {
        let (id, held) = (s.id(), self.shape_of(x)?);
        let [device] = self.runs else { return Err(line(id, Error::SeveralSenders)) };
        let versions = self.versions(|p, s| Ok(moved(p.program, s, *device)?))?;
        for (k, (to, _)) in versions[0].iter().enumerate() {
            for (v, all) in versions.iter().enumerate() {
                let (block, held) = (&all[k].1, held.iter().map(|n| n.0[v]).collect::<Vec<_>>());
                if block.iter().zip(&held).any(|(b, n)| b.end > *n) || block.len() != held.len() {
                    return Err(line(id, Error::Outside { block: block.clone(), value: x.clone(), shape: held }));
                }
            }
            let cells = spans(&versions.iter().map(|all| all[k].1.clone()).collect::<Vec<_>>());
            self.numbered = true;
            let call = format!("&Call {{ id: &id(\"{id}\"), group: &[device, {to}], device, format: {} }}", form(&s.placed.instr.out.ty));
            let part = if lens(&cells) == held { String::new() } else { format!(".block(&{})", self.formulas.block(&cells)?) };
            self.line(1, &format!("d.net.send({call}, &{}{part}).map_err(at(\"{id}\"))?;", self.names[x]));
        }
        Ok(())
    }

    /// The devices that communicate in a line; for a `move` that is received, the two ends of the message.
    fn groups(&self, s: &Step) -> Result<Cases<Vec<usize>>, Error> {
        self.cases(|d| {
            let all = self.program.members_with(s, d, &self.values)?.ok_or_else(|| line(s.id(), Error::NoGroup))?;
            Ok(if matches!(s.placed.instr.op.kind(), Kind::Move { .. }) { vec![all[0], d] } else { all })
        })
    }

    fn call(&mut self, s: &Step) -> String {
        self.numbered = true;
        format!("&Call {{ id: &id(\"{}\"), group: &group, device, format: {} }}", s.id(), form(self.sent(s)))
    }

    pub(crate) fn all_reduce(&mut self, s: &Step) -> Result<(), Error> {
        let (op, (id, y, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, ReduceOp::Sum) = (&op.operands()[0].value, op.reduce_op()?);
        fits(&id, &self.shape_of(x)?, &shape)?;
        self.collective(s, x, &y, |call, x| format!("d.net.all_reduce({call}, ReduceOp::Sum, &{x})"))
    }

    pub(crate) fn all_gather(&mut self, s: &Step) -> Result<(), Error> {
        let (op, (id, y, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, axis, order) = (&op.operands()[0].value, op.axis("axis")?, op.order().ok_or(moonlet_runtime::Error::NoOrder)?);
        let k = s.placed.instr.out.ty.axes.iter().position(|a| a.name == *axis).ok_or_else(|| moonlet_runtime::Error::NoAxis { axis: axis.clone() })?;
        let mut made = self.shape_of(x)?;
        made[k] = made[k].times(order.len());
        fits(&id, &made, &shape)?;
        self.collective(s, x, &y, |call, x| format!("d.net.all_gather({call}, {k}, &{order:?}, &{x})"))
    }

    /// A standard collective. A device that a stage does not list is alone and keeps its value.
    fn collective(&mut self, s: &Step, x: &ValueName, y: &str, call: impl Fn(&str, &str) -> String) -> Result<(), Error> {
        let (id, x, groups) = (s.id(), self.names[x].clone(), self.groups(s)?);
        let (alone, together) = (groups.iter().any(|g| g.1.len() == 1), groups.iter().any(|g| g.1.len() > 1));
        if !together {
            self.line(1, &format!("let {y} = {x}.clone();"));
            return Ok(());
        }
        // arrays of different lengths have different types
        let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
        self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
        let call = format!("{}.map_err(at(\"{id}\"))?", call(&self.call(s), &x));
        self.line(1, &match alone {
            true => format!("let {y} = if group.len() == 1 {{ {x}.clone() }} else {{ {call} }};"),
            false => format!("let {y} = {call};"),
        });
        Ok(())
    }

    /// The instruction, its first result in the source, and the local shape of that.
    pub(crate) fn site(&self, s: &Step) -> Result<(InstrRef, String, Vec<Num>), Error> {
        let out = &s.placed.instr.out;
        Ok((s.id(), self.names[&out.name].clone(), self.made()?.swap_remove(0)))
    }

    /// The shape of what is read of every operand, and the cells of those of which only a part is read.
    pub(crate) fn reads(&self, s: &Step) -> Result<(Vec<Vec<Num>>, Cuts), Error> {
        let c = &s.placed.instr.op;
        let (mut cuts, mut inputs) = (vec![], vec![]);
        for (k, o) in c.operands().iter().enumerate() {
            let held = self.shape_of(&o.value)?;
            if o.axes.is_empty() {
                inputs.push(held);
                continue;
            }
            let cells = self.cases(|d| Ok(spans(&self.versions(|p, s| Ok(p.compute(s, d)?.reads(o)?))?)))?;
            let read = lens(&cells[0].1);
            if cells.iter().any(|(_, r)| lens(r) != read) {
                return Err(line(s.id(), Error::DifferentReads { value: o.value.clone() }));
            }
            if read != held {
                cuts.push((k, cells));
            }
            inputs.push(read);
        }
        Ok((inputs, cuts))
    }

    /// Defines `in0`, `in1`, … as what is read of the operands, inside of a block.
    pub(crate) fn bring(&mut self, s: &Step, cuts: Cuts) -> Result<(), Error> {
        let operands = s.placed.instr.op.operands();
        let tuple = |all: Vec<String>| if let [one] = &all[..] { one.clone() } else { format!("({})", all.join(", ")) };
        // all values are read in one line, before any other name is defined
        let numbers = (0..operands.len()).map(|k| format!("in{k}")).collect();
        self.line(2, &format!("let {} = {};", tuple(numbers), tuple(operands.iter().map(|o| format!("&{}", self.names[&o.value])).collect())));
        for (k, cells) in cuts {
            self.choose(2, "cells", &self.texts(cells, |f, c| f.block(c))?);
            self.line(2, &format!("let in{k} = &in{k}.block(&cells);"));
        }
        Ok(())
    }

    /// Code that somebody else wrote for an instruction. It sees only the pieces that it needs, and of the devices only the group.
    fn given(&mut self, s: &Step, emitter: &dyn Emitter) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let collective = matches!(c.kind(), Kind::Collective(_));
        let (inputs, cuts) = self.reads(s)?;
        let outs: Vec<_> = s.placed.instr.outs().collect();
        // refused if a size is not known
        let fixed = |all: Vec<Vec<Num>>| all.iter().map(|shape| shape.iter().map(Num::fixed).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>().ok_or(Error::GivenSizes);
        let (inputs, outputs) = (fixed(inputs)?, fixed(self.made()?)?);
        let text = emitter.write(&Site { op: c, inputs, outputs: outputs.clone(), out: &s.placed.instr.out.ty }).map_err(|reason| Error::Line { line: s.id(), reason })?;
        let tuple = |all: Vec<String>| if let [one] = &all[..] { one.clone() } else { format!("({})", all.join(", ")) };
        let made: Vec<_> = outs.iter().map(|o| self.names[&o.name].clone()).collect();
        let (made_as, id) = (tuple(made.clone()), s.id());
        if collective {
            let groups = self.groups(s)?;
            let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
            self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
            let types = tuple(vec!["Tensor".to_string(); outs.len()]);
            self.line(1, &format!("let {made_as} = (|net: &mut dyn Transport, call: &Call| -> Result<{types}, Reason> {{"));
        } else {
            self.line(1, &format!("let {made_as} = {{"));
        }
        self.bring(s, cuts)?;
        if collective {
            self.line(2, "Ok({");
            text.lines().for_each(|l| self.line(3, l));
            self.line(2, "})");
            let call = self.call(s);
            self.line(1, &format!("}})(&mut *d.net, {call}).map_err(at(\"{id}\"))?;"));
        } else {
            text.lines().for_each(|l| self.line(2, l));
            self.line(1, "};");
        }
        for (name, shape) in made.iter().zip(&outputs) {
            self.line(1, &format!("assert_eq!({name}.shape(), {shape:?});"));
        }
        if !collective {
            for (o, (name, shape)) in outs.iter().zip(made.iter().zip(&outputs)) {
                self.fill(s, &o.ty, name, shape)?;
            }
        }
        Ok(())
    }

    /// Writes the value of the type into the padded cells of a result. The code for it cannot, because it does not know the device.
    fn fill(&mut self, s: &Step, ty: &Type, y: &str, shape: &[usize]) -> Result<(), Error> {
        if !ty.axes.iter().any(|a| matches!(a.size, Size::Padded { .. })) {
            return Ok(());
        }
        let cells = self.cases(|d| Ok(Compute::with(self.program, s, d, &self.values)?.actual(ty)?))?;
        self.line(1, &format!("let {y} = {{"));
        self.choose(2, "cells", &strings(cells, |c| format!("{c:?}")));
        self.line(2, &format!("let mut y = Tensor::full(vec!{shape:?}, {:?});", fill_value(ty)?));
        self.line(2, &format!("y.put(&{:?}, &{y}.block(&cells));", vec![0; shape.len()]));
        self.line(2, "y");
        self.line(1, "};");
        Ok(())
    }

    pub(crate) fn pad(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (_, y, shape) = self.site(s)?;
        let (x, from) = (&c.operands()[0].value, self.shape_of(&c.operands()[0].value)?);
        // the cells that are copied, and the piece of the result that they are a part of
        let cells = self.cases(|d| {
            let each = self.versions(|p, s| {
                let c = p.compute(s, d)?;
                Ok((pad_cells(&c, &p.local_shape(&c.inputs[0].ty)?)?, c.block(c.out)?))
            })?;
            let (copied, pieces): (Vec<_>, Vec<_>) = each.into_iter().unzip();
            Ok(spans(&copied).into_iter().zip(spans(&pieces)).collect::<Vec<_>>())
        })?;
        let axes = &s.placed.instr.out.ty.axes;
        let cells = cells.into_iter().map(|(d, all)| {
            let one = |(axis, (cells, piece)): (&Axis, (Span, Span))| Ok([0, 1].map(|end| self.formulas.least(&axis.name, &piece[end], &cells[end])));
            let all = axes.iter().zip(all).map(one).map(|r: Result<_, Error>| r.and_then(|[from, to]| Ok([from?, to?]))).collect::<Result<Vec<_>, _>>()?;
            Ok((d, all))
        });
        let cells = cells.collect::<Result<_, Error>>()?;
        self.copy(x, &from, &y, &shape, &cells, &format!("{:?}", c.number("value")? as f64))
    }

    pub(crate) fn trim(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (id, y, shape) = self.site(s)?;
        let (x, axis, from) = (&c.operands()[0].value, c.axis("axis")?, self.shape_of(&c.operands()[0].value)?);
        let cells = self.cases(|d| {
            Ok(spans(&self.versions(|p, s| {
                let c = p.compute(s, d)?;
                Ok(trim_cells(&c, axis, &p.local_shape(&c.inputs[0].ty)?))
            })?))
        })?;
        cells.iter().try_for_each(|(_, c)| fits(&id, &lens(c), &shape))?;
        let text = |all: Vec<Span>| all.iter().map(|[from, to]| Ok([self.formulas.num(from)?, self.formulas.num(to)?])).collect::<Result<Vec<_>, Error>>();
        let cells = cells.into_iter().map(|(d, all)| Ok((d, text(all)?))).collect::<Result<_, Error>>()?;
        self.copy(x, &from, &y, &shape, &cells, "0.0")
    }

    /// Copies a block of cells of `x` to the start of a new value that is filled with `fill`. Every axis has a first cell and an end.
    fn copy(&mut self, x: &ValueName, from: &[Num], y: &str, shape: &[Num], cells: &Cases<Vec<[String; 2]>>, fill: &str) -> Result<(), Error> {
        self.line(1, &format!("let {y} = {{"));
        self.line(2, &format!("let x = {}.data();", self.names[x]));
        let (mut ranges, mut read, mut write) = (vec![], vec![], vec![]);
        for axis in 0..from.len() {
            let each = self.regroup(cells, |c| c[axis].clone());
            read.push(format!("i{axis}"));
            let (range, start) = match &each[..] {
                [(_, [start, end])] => (format!("{start}..{end}"), start.clone()),
                _ => {
                    self.choose(2, &format!("(from{axis}, to{axis})"), &strings(each, |[start, end]| format!("({start}, {end})")));
                    (format!("from{axis}..to{axis}"), format!("from{axis}"))
                }
            };
            write.push(match &start[..] {
                "0" => format!("i{axis}"),
                // rustc warns about parentheses around a whole index
                _ if from.len() == 1 => format!("i{axis} - {start}"),
                _ => format!("(i{axis} - {start})"),
            });
            ranges.push(range);
        }
        self.line(2, &format!("let mut y = vec![{fill}; {}];", self.formulas.num(&product(shape))?));
        for (axis, r) in ranges.iter().enumerate() {
            self.line(2 + axis, &format!("for i{axis} in {r} {{"));
        }
        let texts = |all: &[Num]| all.iter().map(|n| self.formulas.num(n)).collect::<Result<Vec<_>, _>>();
        self.line(2 + from.len(), &format!("y[{}] = x[{}];", index(&write, &texts(shape)?), index(&read, &texts(from)?)));
        (2..2 + from.len()).rev().for_each(|n| self.line(n, "}"));
        self.line(2, &format!("Tensor::new(vec!{}, y)", self.formulas.list(shape)?));
        self.line(1, "};");
        Ok(())
    }

    /// The cases of a part of a value.
    pub(crate) fn regroup<T, U: PartialEq>(&self, cases: &Cases<T>, part: impl Fn(&T) -> U) -> Cases<U> {
        let of = |d: usize| cases.iter().find(|c| c.0.contains(&d)).map(|c| part(&c.1)).expect("every device has a case");
        self.cases(|d| Ok(of(d))).expect("nothing fails")
    }
}

/// The format of a type in the source.
fn form(ty: &Type) -> String {
    format!("Format::standard(\"{}\")", ty.elem)
}

/// A mistake here would give wrong numbers instead of an error.
fn fits(id: &InstrRef, made: &[Num], shape: &[Num]) -> Result<(), Error> {
    let largest = |all: &[Num]| all.iter().map(Num::largest).collect();
    if made == shape { Ok(()) } else { Err(line(id.clone(), Error::Shape { made: largest(made), expected: largest(shape) })) }
}

pub(crate) fn line(line: InstrRef, e: Error) -> Error {
    Error::Line { line, reason: e.into() }
}

fn lens(block: &[Span]) -> Vec<Num> {
    block.iter().map(|[from, to]| to.less(from)).collect()
}

/// The number of cells of a shape.
pub(crate) fn product(shape: &[Num]) -> Num {
    let versions = (0..shape.first().map_or(1, |n| n.0.len())).map(|v| shape.iter().map(|n| n.0[v]).product());
    Num(versions.collect())
}

/// The largest shape that a value can have.
fn most(ty: &Type) -> Result<Vec<usize>, Error> {
    let whole = || Ok(whole_shape(ty)?);
    if ty.axes.iter().any(|a| a.size.bound().is_some()) { ty.axes.iter().map(|a| a.size.most()).collect::<Option<_>>().map_or_else(whole, Ok) } else { whole() }
}

pub(crate) fn strings<T>(cases: Cases<T>, text: impl Fn(&T) -> String) -> Cases<String> {
    cases.into_iter().map(|(d, x)| (d, text(&x))).collect()
}

/// The place of a cell in row-major order: `(i0 * 3 + i1) * 4 + i2`.
fn index(at: &[String], shape: &[String]) -> String {
    let all = at.iter().zip(shape).enumerate();
    all.fold(String::new(), |outer, (k, (i, n))| match (k, &n[..]) {
        (0, _) => i.clone(),
        (_, "1") => format!("{outer} + {i}"),
        (1, _) => format!("{outer} * {n} + {i}"),
        _ => format!("({outer}) * {n} + {i}"),
    })
}

/// A Rust name for every value: `y.p` is `y_p`. If two values would get the same name, the later one gets a number.
fn names<'a>(values: impl Iterator<Item = &'a ValueName>, taken: Vec<String>) -> HashMap<&'a ValueName, String> {
    let mut used: HashSet<String> = TAKEN.split_whitespace().map(|s| s.to_string()).chain(taken).collect();
    let mut names = HashMap::new();
    for v in values {
        let mut name: String = plain(v);
        if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
            name.insert(0, 'v');
        }
        let free = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}"))).find(|n| !used.contains(n)).expect("endless");
        used.insert(free.clone());
        names.insert(v, free);
    }
    names
}

pub(crate) fn plain(v: impl Display) -> String {
    v.to_string().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_get_different_names() {
        let values: Vec<ValueName> = ["y.p", "y_p", "W", "match", "d", "_", "2x", "가", "a@1.to1", "Some"].iter().map(|v| v.parse().unwrap()).collect();
        let names = names(values.iter(), vec![]);
        let got: Vec<_> = values.iter().map(|v| names[v].as_str()).collect();
        assert_eq!(got, ["y_p", "y_p_2", "W", "match_2", "d_2", "v_", "v2x", "v__2", "a_1_to1", "Some_2"]);
    }

    #[test]
    fn places_of_cells() {
        let i = |n| (0..n).map(|k| format!("i{k}")).collect::<Vec<_>>();
        let n = |shape: &[usize]| shape.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(index(&i(1), &n(&[5])), "i0");
        assert_eq!(index(&i(2), &n(&[5, 1])), "i0 + i1");
        assert_eq!(index(&i(3), &n(&[2, 3, 4])), "(i0 * 3 + i1) * 4 + i2");
    }

    fn split(text: &str) -> Files {
        moonlet_split::split(text).unwrap()
    }

    #[test]
    fn all_refused_instructions_are_listed() {
        let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op hop x{*} → {*}

program
  chip:ld1: load x ← ext → x : {tok:3} f64 ^
  chip:h1: hop x[tok] → y : {tok:3} f64 ^  after(chip:ld1)
  chip:h2: hop y[tok] → z : {tok:3} f64 ^  after(chip:h1)
  return z
";
        let e = sources(&split(text)).unwrap_err().to_string();
        assert!(e.starts_with("2 instructions cannot be built:\n  p0.prog: chip:h1: hop: not implemented; there are matmul, mul, add,"), "{e}");
        assert!(e.contains("\n  p0.prog: chip:h2: hop: not implemented"), "{e}");
    }

    #[test]
    fn code_from_outside_needs_numbers() {
        let text = |tok: &str| format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nop hop x{{*}} → {{*}}\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:{tok}, h:2}} f64 ^\n  chip:h1: hop x[tok, h] → y : {{tok:{tok}, h:2}} f64 ^  after(chip:ld1)\n  return y\n");
        let mut emitters = Emitters::standard();
        let hop: moonlet::ops::OpDef = "hop x{*} → {*}".parse().unwrap();
        emitters.add_fn(hop, |_| Ok("in0.clone()".to_string())).unwrap();
        assert!(sources_with(&split(&text("3")), &emitters).unwrap().programs["p0"].contains("in0.clone()"));
        let e = sources_with(&split(&text("..3")), &emitters).unwrap_err().to_string();
        assert!(e.starts_with("1 instructions cannot be built:\n  p0.prog: chip:h1: hop: the code that was added for this instruction needs numbers"), "{e}");
    }

    /// A value goes right after the last line that reads it, and what is returned stays.
    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = split(include_str!("../../../../examples/matmul-2-chips.system.moonlet"));
        let text = sources(&files).unwrap().programs.remove("p0").unwrap();
        let lines = text.lines().map(str::trim).filter_map(|l| l.strip_prefix("// chip:").or(l.strip_prefix("// nvswitch:")).map(|l| l.split(':').next().unwrap()).or(l.starts_with("drop(").then_some(l)));
        assert_eq!(lines.collect::<Vec<_>>(), ["ld1", "ld2", "m1", "drop(W);", "drop(x);", "ar1", "drop(y_p);"]);
    }

    #[test]
    fn the_folder_is_checked() {
        let mut files = split(include_str!("../../../../examples/matmul-2-chips.system.moonlet"));
        files.remove("p0.prog");
        assert!(sources(&files).unwrap_err().to_string().contains("p0.prog, which is missing"));
    }
}
