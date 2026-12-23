//! Device program → Rust source.

use crate::bounds::{nums, spans, Bounded, Formulas, Num, Span, Used};
use crate::emitters::{Emitter, Emitters, Site, Writer};
use crate::{Error, Refused, Sources};
use moonlet::ops::{self, Instructions, Kind};
use moonlet::{dtype, Addend, Axis, InstrRef, ReduceOp, Size, SystemFile, Type, Value, ValueName};
use moonlet_cpu::{pad_cells, trim_cells};
use moonlet_runtime::{block, input_name, last_uses, moved, unsupported, whole_shape, Compute, Unsupported};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, Step, Values, PLAN, PROGRAM};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Display;
use std::ops::Range;

/// How many lines of the IR a function calls. `rustc` needs more than twice the time for a function that is twice as long.
const LINES: usize = 32;

/// The keywords of Rust, which cannot be the names of values.
const KEYWORDS: &str = "Self abstract as async await become box break const continue crate do dyn else enum extern false final fn for gen if impl in let loop macro \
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
    if system.sections.iter().all(|s| s.returns.is_empty()) {
        return Err(Error::NothingReturned);
    }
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
        let text = Emit::new(p, &versions[name], &bounded, runs, emitters).file(name, plan.devices.len()).map_err(|e| Error::Program { program: name.clone(), reason: e.into() })?;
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
            Kind::Compute => emitters.computed(&i.op),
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
    /// The last line that uses a value, as the interpreter counts it.
    last: HashMap<&'a ValueName, usize>,
    /// The values that the source sets.
    set: HashSet<String>,
    functions: Functions,
    /// The function that is written.
    text: String,
    /// Whether it uses the number of the device.
    numbered: bool,
}

/// The functions that compute. Lines of the IR with the same code share one, such as those of the layers of a model.
#[derive(Default)]
struct Functions {
    /// The names, by the mnemonic and everything after the name.
    names: HashMap<(String, String), String>,
    text: String,
}

impl Functions {
    fn name(&mut self, mnemonic: &str, code: String) -> String {
        let key = (plain(mnemonic), code);
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let name = format!("{}_{}", key.0, self.names.keys().filter(|k| k.0 == key.0).count() + 1);
        self.text.push_str(&format!("\nfn {name}{}", key.1));
        self.names.insert(key, name.clone());
        name
    }
}

/// Something that is written by itself.
struct Aside {
    text: String,
    numbered: bool,
    sizes: Used,
}

impl<'a> Emit<'a> {
    fn new(program: &'a DeviceProgram, versions: &'a [DeviceProgram], bounded: &'a Bounded, runs: &'a [usize], emitters: &'a Emitters) -> Emit<'a> {
        // the output of a line of another program is not on this device
        let own = program.steps.iter().filter(|s| s.section == program.section);
        let names = names(own.flat_map(|s| s.placed.instr.outs()).map(|o| &o.name));
        Emit { program, values: program.values(), versions: versions.iter().map(Version::new).collect(), bounded, formulas: Formulas::new(bounded), at: 0, emitters, runs, names, last: last_uses(program), set: HashSet::new(), functions: Functions::default(), text: String::new(), numbered: false }
    }

    fn file(mut self, name: &str, devices: usize) -> Result<String, Error> {
        let p = self.program;
        let mut last: HashMap<usize, Vec<&ValueName>> = HashMap::new();
        self.last.iter().for_each(|(v, k)| last.entry(*k).or_default().push(*v));
        let (mut calls, mut code) = (String::new(), String::new());
        for (n, steps) in p.steps.chunks(LINES).enumerate() {
            let part = self.aside(|e| {
                for (k, s) in steps.iter().enumerate() {
                    e.at = n * LINES + k;
                    let of = s.section.iter().filter(|_| s.section != p.section).map(|n| format!("{n}/")).collect::<String>();
                    e.line(1, &format!("// {of}{s}"));
                    e.step(s)?;
                    // in the order of the program, so that the source is always the same
                    let mut done: Vec<_> = last.get(&e.at).into_iter().flatten().filter_map(|v| e.names.get(*v)).cloned().collect();
                    if matches!(s.placed.instr.op.kind(), Kind::Send { .. }) && !s.receives {
                        done.retain(|v| *v != e.names[&s.placed.instr.out.name]); // the sender does not have what it sends under the new name
                    }
                    done.sort();
                    done.iter().for_each(|v| e.line(1, &format!("v.{v}.clear();")));
                    e.text.push('\n');
                }
                Ok(())
            })?;
            let number = if part.numbered { "    let device = d.number;\n\n" } else { "" };
            let start = format!("{number}{}", self.formulas.definitions(part.sizes));
            let uses = |what: &str| start.contains(what) || part.text.contains(what);
            let d = if ["d.number", "d.size(", "d.load(", "d.net"].into_iter().any(uses) { "d" } else { "_" };
            let name = format!("lines{}", n + 1); // the other functions have a _ before the number
            calls.push_str(&format!("    {name}(d, &mut v)?;\n"));
            code.push_str(&format!("\nfn {name}({d}: &mut Device, v: &mut Values) -> Result<(), Error> {{\n{start}{}    Ok(())\n}}\n", part.text));
        }
        code.push_str(&self.functions.text);
        let results: Vec<_> = p.returns.iter().map(|v| format!("v.{}.take()", self.names[v])).collect();
        let returns: Vec<_> = p.returns.iter().map(|v| format!("({:?}, {:?})", v.to_string(), self.values.get(v).expect("a device holds what it returns").ty.elem.to_string())).collect();
        let mut fields = String::new();
        for v in p.steps.iter().flat_map(|s| s.placed.instr.outs()).filter_map(|o| self.names.get(&o.name)) {
            if self.set.remove(v) {
                fields.push_str(&format!("    {v}: Slot,\n"));
            }
        }
        let (d, values) = match p.steps.is_empty() {
            true => ("_", String::new()),
            false => {
                calls.insert_str(0, "    let mut v = Values::default();\n");
                ("d", format!("\n/// The values of the IR, with their names.\n#[derive(Default)]\nstruct Values {{\n{fields}}}\n"))
            }
        };

        let mut loads = vec![];
        for s in &p.steps {
            if let Kind::Load { source, .. } = s.placed.instr.op.kind() {
                loads.push(format!("({:?}, &{:?})", input_name(p, source), most(&s.placed.instr.out.ty)?));
            }
        }
        let has = |what: &str| code.contains(what);
        let uses: Vec<_> = [("Addend", has("Addend::")), ("Bounds", !self.bounded.is_empty()), ("Call", has("&Call {")), ("Device", true), ("Error", true), ("Format", has("Format::")), ("Program", true), ("Reason", has(", Reason> {")), ("ReduceOp", has("ReduceOp::")), ("ReduceOrder", has("ReduceOrder::")), ("Slot", !p.steps.is_empty()), ("Tensor", true), ("Transport", has("dyn Transport"))]
            .into_iter()
            .filter(|u| u.1)
            .map(|u| u.0)
            .chain(has("map_err(at(").then_some("at"))
            .chain(has("id: &id(").then_some("id"))
            .chain(has(".set(round(").then_some("round"))
            .chain((has("= maximum(") || has("| maximum(")).then_some("maximum"))
            .chain(has("= minimum(").then_some("minimum"))
            .chain(has("in largest(").then_some("largest"))
            .chain(has("= row(").then_some("row"))
            .chain(has("RowsOnce::").then_some("RowsOnce"))
            .collect();
        let (main, table) = if self.bounded.is_empty() { ("main(&PROGRAM, lines)", String::new()) } else { ("main_sized(&PROGRAM, &SIZES, lines)", format!("\n{}", self.bounded.table())) };
        Ok(format!(
            "//! {name}{PROGRAM}, for {} of {devices} devices. Generated by moonlet build; not meant to be edited.
//!
//! A comment with a line of the IR precedes the code for it. `lines` goes through all of them, {LINES} in each function. What
//! computes is in the functions after that, and lines that compute the same share one. Values are dense arrays in row-major order.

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
    returns: &[{}],
}};
{table}{values}
fn main() -> std::process::ExitCode {{
    moonlet_device::{main}
}}

fn lines({d}: &mut Device) -> Result<Vec<Tensor>, Error> {{
{calls}    Ok(vec![{}])
}}
{code}",

            self.runs.len(),
            uses.join(", "),
            p.source,
            self.runs,
            loads.join(", "),
            returns.join(", "),
            results.join(", "),
        ))
    }

    /// Writes something, but not into the function that is written now.
    fn aside(&mut self, write: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<Aside, Error> {
        let (text, numbered, sizes) = (std::mem::take(&mut self.text), std::mem::take(&mut self.numbered), self.formulas.swap(Used::new()));
        write(self)?;
        let text = std::mem::replace(&mut self.text, text);
        let sizes = self.formulas.within(self.formulas.swap(sizes), &text);
        Ok(Aside { text, numbered: std::mem::replace(&mut self.numbered, numbered), sizes })
    }

    /// The call of a function with the body that `write` writes. The operands are there as `in0`, `in1`, …, and a collective also
    /// has `net` and `call`.
    pub(crate) fn function(&mut self, s: &Step, returns: &str, write: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<String, Error> {
        self.function_over(s, None, returns, write)
    }

    /// Like [`function`](Emit::function), and the operand `over`, by its number, belongs to the function, which can change it. If nobody reads it later, under
    /// any name, that copies nothing. Otherwise it is copied before the first change.
    pub(crate) fn function_over(&mut self, s: &Step, over: Option<usize>, returns: &str, write: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<String, Error> {
        let op = &s.placed.instr.op;
        let body = self.aside(write)?;
        let mut inputs: Vec<(String, String)> = vec![];
        if matches!(op.kind(), Kind::Collective(_)) {
            inputs.push(("net: &mut dyn Transport".to_string(), "&mut *d.net".to_string()));
            inputs.push(("call: &Call".to_string(), self.call(s)));
        }
        inputs.extend(op.operands().iter().enumerate().map(|(k, o)| {
            let v = &self.names[&o.value];
            if over != Some(k) {
                return (format!("in{k}: &Tensor"), format!("&v.{v}"));
            }
            let done = self.last[&o.value] == self.at && op.operands().iter().filter(|x| x.value == o.value).count() == 1;
            (format!("mut in{k}: Tensor"), format!("v.{v}.{}()", if done { "take" } else { "clone" }))
        }));
        if body.numbered {
            self.numbered = true;
            inputs.push(("device: usize".to_string(), "device".to_string()));
        }
        inputs.extend(self.formulas.mention(body.sizes).into_iter().map(|n| (format!("{n}: usize"), n)));
        let (takes, given): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
        let name = self.functions.name(op.mnemonic(), format!("({}) -> {returns} {{\n{}}}\n", takes.join(", "), body.text));
        Ok(format!("{name}({})", given.join(", ")))
    }

    /// Keeps a value.
    fn keep(&mut self, v: &ValueName, made: &str) {
        let y = self.names[v].clone();
        self.line(1, &format!("v.{y}.set({made});"));
        self.set.insert(y);
    }

    /// Rounds a result to its element type, as the interpreter does, and keeps it.
    fn rounded(&mut self, s: &Step, o: &Value, made: &str) {
        match o.ty.elem == dtype::f64() {
            true => self.keep(&o.name, made),
            false => self.keep(&o.name, &format!("round({made}, \"{}\").map_err(at(\"{}\"))?", o.ty.elem, s.id())),
        }
    }

    /// Keeps what a line computed that has two results.
    pub(crate) fn put_both(&mut self, s: &Step, made: &str) {
        self.line(1, &format!("let (made0, made1) = {made};"));
        s.placed.instr.outs().zip(["made0", "made1"]).for_each(|(o, name)| self.rounded(s, o, name));
    }

    /// Keeps what a line computed that has one result.
    pub(crate) fn put(&mut self, s: &Step, made: &str) {
        self.rounded(s, &s.placed.instr.out, made);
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
        let (id, shape) = (s.id(), self.made()?.swap_remove(0));
        let fits = |made: &[Num]| fits(&id, made, &shape);
        match op.kind() {
            Kind::Load { source, .. } => {
                let cases = self.cases(|d| Ok(spans(&self.versions(|p, s| Ok(block(&p.program.machine, &s.placed.instr.out.ty, p.program.local(d)?)?))?)))?;
                for (_, b) in &cases {
                    fits(&lens(b))?;
                }
                self.choose(1, "block", &self.texts(cases, |f, b| f.block(b))?);
                let whole = self.formulas.list(&nums(&self.versions(|_, s| Ok(whole_shape(&s.placed.instr.out.ty)?))?))?;
                self.keep(&out.name, &format!("d.load({:?}, &{whole}, &block, \"{}\").map_err(at(\"{id}\"))?", input_name(self.program, source), out.ty.elem));
            }
            Kind::Compute => match self.emitters.computed(op)? {
                Writer::Own(_, write) => write(self, s)?,
                Writer::Given(e) => self.given(s, &**e)?,
            },
            Kind::Collective(_) => match self.emitters.collective(op)? {
                Writer::Own(_, write) => write(self, s)?, // the transport rounds sums
                Writer::Given(e) => self.given(s, &**e)?,
            },
            Kind::Loop { .. } => return Err(Error::Loop),
            Kind::Send { x, .. } | Kind::Move { x, .. } => {
                let ends = self.groups(s)?;
                fits(&if s.receives { shape.clone() } else { self.shape_of(x)? })?;
                self.choose(1, "group", &strings(ends, |g| format!("{g:?}")));
                let (call, shape) = (self.call(s), self.formulas.list(&shape)?);
                match s.receives {
                    true => self.keep(&out.name, &format!("d.net.recv({call}, &{shape}).map_err(at(\"{id}\"))?")),
                    false => self.line(1, &format!("d.net.send({call}, &v.{}).map_err(at(\"{id}\"))?;", self.names[x])),
                }
            }
        }
        Ok(())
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
            self.line(1, &format!("d.net.send({call}, &v.{}{part}).map_err(at(\"{id}\"))?;", self.names[x]));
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
        let (op, (id, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, ReduceOp::Sum) = (&op.operands()[0].value, op.reduce_op()?);
        let order = op.reduce_order().ok_or(moonlet_runtime::Error::NoOrder)?;
        fits(&id, &self.shape_of(x)?, &shape)?;
        self.collective(s, x, |call, x| match order.list() {
            Some(all) => format!("d.net.all_reduce_in({call}, &{}, ReduceOp::Sum, &{x})", if order.is_up() { format!("ReduceOrder::up({})", all.len()) } else { format!("ReduceOrder::of({}).expect(\"not empty\")", summands(all)) }),
            None => format!("d.net.all_reduce({call}, ReduceOp::Sum, &{x})"),
        })
    }

    pub(crate) fn all_gather(&mut self, s: &Step) -> Result<(), Error> {
        let (op, (id, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, axis, order) = (&op.operands()[0].value, op.axis("axis")?, op.order().ok_or(moonlet_runtime::Error::NoOrder)?);
        let k = s.placed.instr.out.ty.axes.iter().position(|a| a.name == *axis).ok_or_else(|| moonlet_runtime::Error::NoAxis { axis: axis.clone() })?;
        let mut made = self.shape_of(x)?;
        made[k] = made[k].times(order.len());
        fits(&id, &made, &shape)?;
        self.collective(s, x, |call, x| format!("d.net.all_gather({call}, {k}, &{order:?}, &{x})"))
    }

    /// A standard collective. A device that a stage does not list is alone and keeps its value.
    fn collective(&mut self, s: &Step, x: &ValueName, call: impl Fn(&str, &str) -> String) -> Result<(), Error> {
        let (id, x, y, groups) = (s.id(), format!("v.{}", self.names[x]), &s.placed.instr.out.name, self.groups(s)?);
        let (alone, together) = (groups.iter().any(|g| g.1.len() == 1), groups.iter().any(|g| g.1.len() > 1));
        if !together {
            self.keep(y, &format!("{x}.clone()"));
            return Ok(());
        }
        // arrays of different lengths have different types
        let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
        self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
        let call = format!("{}.map_err(at(\"{id}\"))?", call(&self.call(s), &x));
        self.keep(y, &if alone { format!("if group.len() == 1 {{ {x}.clone() }} else {{ {call} }}") } else { call });
        Ok(())
    }

    /// The instruction, and the local shape of its first result.
    pub(crate) fn site(&self, s: &Step) -> Result<(InstrRef, Vec<Num>), Error> {
        Ok((s.id(), self.made()?.swap_remove(0)))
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

    /// Cuts `in0`, `in1`, … to what is read of the operands, inside of a function.
    pub(crate) fn bring(&mut self, cuts: Cuts) -> Result<(), Error> {
        for (k, cells) in cuts {
            self.choose(1, "cells", &self.texts(cells, |f, c| f.block(c))?);
            self.line(1, &format!("let in{k} = &in{k}.block(&cells);"));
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
        let made: Vec<_> = if outs.len() == 1 { vec!["made".to_string()] } else { (0..outs.len()).map(|k| format!("made{k}")).collect() };
        let (types, id) = (tuple(vec!["Tensor".to_string(); outs.len()]), s.id());
        if collective {
            let groups = self.groups(s)?;
            let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
            self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
        }
        let call = self.function(s, &if collective { format!("Result<{types}, Reason>") } else { types }, |e| {
            e.bring(cuts)?;
            let depth = if collective { 2 } else { 1 };
            if collective {
                e.line(1, "Ok({");
            }
            text.lines().for_each(|l| e.line(depth, l));
            if collective {
                e.line(1, "})");
            }
            Ok(())
        })?;
        let failed = if collective { format!(".map_err(at(\"{id}\"))?") } else { String::new() };
        self.line(1, &format!("let {} = {call}{failed};", tuple(made.clone())));
        for (name, shape) in made.iter().zip(&outputs) {
            self.line(1, &format!("assert_eq!({name}.shape(), {shape:?});"));
        }
        for (o, (name, shape)) in outs.iter().zip(made.iter().zip(&outputs)) {
            if !collective {
                self.fill(s, &o.ty, name, shape)?;
            }
            self.rounded(s, o, name);
        }
        Ok(())
    }

    /// Writes 0 into the padded cells of a result. The code for it cannot, because it does not know the device.
    fn fill(&mut self, s: &Step, ty: &Type, y: &str, shape: &[usize]) -> Result<(), Error> {
        if !ty.axes.iter().any(|a| matches!(a.size, Size::Padded { .. })) {
            return Ok(());
        }
        let cells = self.cases(|d| Ok(Compute::with(self.program, s, d, &self.values)?.actual(ty)?))?;
        self.line(1, &format!("let {y} = {{"));
        self.choose(2, "cells", &strings(cells, |c| format!("{c:?}")));
        self.line(2, &format!("let mut y = Tensor::full(vec!{shape:?}, 0.0);"));
        self.line(2, &format!("y.put(&{:?}, &{y}.block(&cells));", vec![0; shape.len()]));
        self.line(2, "y");
        self.line(1, "};");
        Ok(())
    }

    /// The numbers of the cells that a device holds, counted in the whole value.
    pub(crate) fn position(&mut self, s: &Step) -> Result<(), Error> {
        let (_, shape) = self.site(s)?;
        // those that are not padding, and the piece that they are a part of
        let cells = self.cases(|d| {
            let each = self.versions(|p, s| {
                let c = p.compute(s, d)?;
                let piece = c.block(c.out)?;
                let counted = |(r, a): (&Range<usize>, &Axis)| a.size.actual().map_or(r.clone(), |n| r.start.min(n)..r.end.min(n));
                Ok((piece.iter().zip(&c.out.axes).map(counted).collect(), piece))
            })?;
            let (cells, pieces): (Vec<_>, Vec<_>) = each.into_iter().unzip();
            Ok((spans(&cells), spans(&pieces)))
        })?;
        let axis = &s.placed.instr.op.axis("axis")?;
        let range = |f: &Formulas, (cells, piece): &(Vec<Span>, Vec<Span>)| Ok(format!("{}..{}", f.least(axis, &piece[0][0], &cells[0][0])?, f.least(axis, &piece[0][1], &cells[0][1])?));
        let call = self.function(s, "Tensor", |e| {
            // here, so that the function gets the sizes that they need
            e.choose(1, "cells", &e.texts(cells, range)?);
            e.line(1, &format!("let mut y = vec![0.0; {}];", e.formulas.num(&shape[0])?));
            e.line(1, "for (y, k) in y.iter_mut().zip(cells) {");
            e.line(2, "*y = k as f64;");
            e.line(1, "}");
            e.line(1, &format!("Tensor::new(vec!{}, y)", e.formulas.list(&shape)?));
            Ok(())
        })?;
        self.put(s, &call);
        Ok(())
    }

    pub(crate) fn pad(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (_, shape) = self.site(s)?;
        let from = self.shape_of(&c.operands()[0].value)?;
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
        self.copy(s, &from, &shape, &cells)
    }

    pub(crate) fn trim(&mut self, s: &Step) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let (id, shape) = self.site(s)?;
        let (axis, from) = (c.axis("axis")?, self.shape_of(&c.operands()[0].value)?);
        let cells = self.cases(|d| {
            Ok(spans(&self.versions(|p, s| {
                let c = p.compute(s, d)?;
                Ok(trim_cells(&c, axis, &p.local_shape(&c.inputs[0].ty)?))
            })?))
        })?;
        cells.iter().try_for_each(|(_, c)| fits(&id, &lens(c), &shape))?;
        let text = |all: Vec<Span>| all.iter().map(|[from, to]| Ok([self.formulas.num(from)?, self.formulas.num(to)?])).collect::<Result<Vec<_>, Error>>();
        let cells = cells.into_iter().map(|(d, all)| Ok((d, text(all)?))).collect::<Result<_, Error>>()?;
        self.copy(s, &from, &shape, &cells)
    }

    /// Copies a block of cells of the operand to the start of a new value, whose other cells are 0. Every axis has a first cell and an end.
    fn copy(&mut self, s: &Step, from: &[Num], shape: &[Num], cells: &Cases<Vec<[String; 2]>>) -> Result<(), Error> {
        let call = self.function(s, "Tensor", |e| e.copied(from, shape, cells))?;
        self.put(s, &call);
        Ok(())
    }

    fn copied(&mut self, from: &[Num], shape: &[Num], cells: &Cases<Vec<[String; 2]>>) -> Result<(), Error> {
        self.line(1, "let x = in0.data();");
        let (mut ranges, mut read, mut write) = (vec![], vec![], vec![]);
        for axis in 0..from.len() {
            let each = self.regroup(cells, |c| c[axis].clone());
            read.push(format!("i{axis}"));
            let (range, start) = match &each[..] {
                [(_, [start, end])] => (format!("{start}..{end}"), start.clone()),
                _ => {
                    self.choose(1, &format!("(from{axis}, to{axis})"), &strings(each, |[start, end]| format!("({start}, {end})")));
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
        self.line(1, &format!("let mut y = vec![0.0; {}];", self.formulas.num(&product(shape))?));
        for (axis, r) in ranges.iter().enumerate() {
            self.line(1 + axis, &format!("for i{axis} in {r} {{"));
        }
        let texts = |all: &[Num]| all.iter().map(|n| self.formulas.num(n)).collect::<Result<Vec<_>, _>>();
        self.line(1 + from.len(), &format!("y[{}] = x[{}];", index(&write, &texts(shape)?), index(&read, &texts(from)?)));
        (1..1 + from.len()).rev().for_each(|n| self.line(n, "}"));
        self.line(1, &format!("Tensor::new(vec!{}, y)", self.formulas.list(shape)?));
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
fn names<'a>(values: impl Iterator<Item = &'a ValueName>) -> HashMap<&'a ValueName, String> {
    let mut used: HashSet<String> = KEYWORDS.split_whitespace().map(|s| s.to_string()).collect();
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

/// The source of a list in `order=`.
fn summands(all: &[Addend]) -> String {
    let one = |a: &Addend| match a {
        Addend::Place(k) => format!("Addend::Place({k})"),
        Addend::Sum(all) => format!("Addend::Sum({})", summands(all)),
    };
    format!("vec![{}]", all.iter().map(one).collect::<Vec<_>>().join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_get_different_names() {
        let values: Vec<ValueName> = ["y.p", "y_p", "W", "match", "d", "_", "2x", "가", "a@1.to1", "Some"].iter().map(|v| v.parse().unwrap()).collect();
        let names = names(values.iter());
        let got: Vec<_> = values.iter().map(|v| names[v].as_str()).collect();
        assert_eq!(got, ["y_p", "y_p_2", "W", "match_2", "d", "v_", "v2x", "v__2", "a_1_to1", "Some"]);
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

    /// A model of `layers` layers that are all the same.
    fn model(layers: usize) -> String {
        let mut text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n".to_string();
        (0..layers).for_each(|k| text += &format!("  chip:ld{0}: load w{k} ← ext → w{k} : {{h:4, f:4}} f32 ^\n", k + 1));
        text += "  chip:ld0: load x0 ← ext → x0 : {t:2, h:4} f32 ^\n";
        for k in 0..layers {
            let after = if k == 0 { "chip:ld0".to_string() } else { format!("chip:e{k}") };
            text += &format!("  chip:m{1}: matmul x{0}[t, h], w{0}[h, f] contract=h → y{0} : {{t:2, f:4}} f32 ^  after({after}, chip:ld{1})\n", k, k + 1);
            text += &format!("  chip:e{1}: rename y{0}[t, f] f→h → x{1} : {{t:2, h:4}} f32 ^  after(chip:m{1})\n", k, k + 1);
        }
        text + &format!("  return x{layers}\n")
    }

    /// The numbers of lines of all functions, by their names.
    fn functions(source: &str) -> BTreeMap<&str, usize> {
        source.split("\nfn ").skip(1).map(|f| (&f[..f.find('(').unwrap()], f.lines().take_while(|l| *l != "}").count())).collect()
    }

    /// `rustc` needs much more than twice the time for a function that is twice as long, so more layers are more functions, and
    /// not longer ones. What computes is there once.
    #[test]
    fn more_layers_make_no_function_longer() {
        let [few, many] = [40, 80].map(|n| sources(&split(&model(n))).unwrap().programs.remove("p0").unwrap());
        let (few, many) = (functions(&few), functions(&many));
        assert_eq!(few.values().max(), many.values().max());
        let computes = |all: &BTreeMap<&str, usize>| all.keys().filter(|n| n.contains('_')).map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!((computes(&few), computes(&many)), (vec!["matmul_1".to_string(), "rename_1".to_string()], vec!["matmul_1".to_string(), "rename_1".to_string()]));
        // 121 and 241 lines
        assert_eq!([&few, &many].map(|all| all.keys().filter(|n| n.starts_with("lines") && n.len() > 5).count()), [4, 8]);
    }

    /// Instructions with other sizes, or with another name, have functions of their own.
    #[test]
    fn functions_are_shared_by_their_code() {
        let mut f = Functions::default();
        let mut name = |mnemonic, code: &str| f.name(mnemonic, code.to_string());
        assert_eq!([name("mul", "(a)"), name("mul", "(b)"), name("mul_1", "(a)"), name("mul", "(a)")], ["mul_1", "mul_2", "mul_1_1", "mul_1"]);
        assert_eq!(f.text, "\nfn mul_1(a)\nfn mul_2(b)\nfn mul_1_1(a)");
    }

    /// A value goes right after the last line that reads it, and what is returned stays.
    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = split(include_str!("../../../../examples/matmul-2-chips.system.moonlet"));
        let text = sources(&files).unwrap().programs.remove("p0").unwrap();
        let lines = text.lines().map(str::trim).filter_map(|l| l.strip_prefix("// chip:").or(l.strip_prefix("// nvswitch:")).map(|l| l.split(':').next().unwrap()).or(l.ends_with(".clear();").then_some(l)));
        assert_eq!(lines.collect::<Vec<_>>(), ["ld1", "ld2", "m1", "v.W.clear();", "v.x.clear();", "ar1", "v.y_p.clear();"]);
    }

    #[test]
    fn the_folder_is_checked() {
        let mut files = split(include_str!("../../../../examples/matmul-2-chips.system.moonlet"));
        files.remove("p0.prog");
        assert!(sources(&files).unwrap_err().to_string().contains("p0.prog, which is missing"));
    }
}
