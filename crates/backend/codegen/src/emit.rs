//! Device program → Rust source.

use crate::emitters::{Emitter, Emitters, Site, Writer};
use crate::Sources;
use moonlet::ops::{self, Instructions, Kind};
use moonlet::{dtype, ReduceOp, Size, SystemFile, Type, Value, ValueName};
use moonlet_cpu::{pad_cells, trim_cells};
use moonlet_runtime::{block, fill_value, input_name, last_uses, moved, unsupported, whole_shape, Compute};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, Step, PLAN, PROGRAM};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Display;
use std::ops::Range;

/// Names that a value cannot have in the source: what the source uses itself, and the keywords of Rust. Inside the block of an
/// instruction there are more names, but there all values are read before the first of them is defined.
const TAKEN: &str = "at block d device drop group id main lines \
    round row Call Device Err Format None Ok Option PROGRAM Program ReduceOp Result Some String Tensor Transport \
    Self abstract as async await become box break const continue crate do dyn else enum extern false final fn for gen if impl in let loop macro \
    match mod move mut override priv pub ref return self static struct super trait true try type typeof union unsafe unsized use \
    virtual where while yield";

/// Writes the source of every program of a folder that `moonlet split` wrote. Checks the folder like [`moonlet_split::join`].
/// If there are instructions that cannot be built, the error lists all of them.
pub fn sources(files: &Files) -> Result<Sources, String> {
    sources_with(files, &Emitters::standard())
}

/// Like [`sources`], with the instructions that `emitters` knows.
pub fn sources_with(files: &Files, emitters: &Emitters) -> Result<Sources, String> {
    sources_from(files, emitters, &ops::known())
}

/// Like [`sources_with`], with another table of instructions than the default one.
pub fn sources_from(files: &Files, emitters: &Emitters, known: &Instructions) -> Result<Sources, String> {
    let text = moonlet_split::join_with(files, known).map_err(|e| e.to_string())?;
    let system = SystemFile::parse_with(moonlet_split::SYSTEM, &text, known).map_err(|e| e.to_string())?;
    // one program returns a value (RT3)
    let made = |s: &moonlet::Section| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| Some(&v.name) == s.returns.as_ref()).cloned();
    let returns = system.sections.iter().find_map(made).ok_or("nothing is returned")?;
    let plan = RunPlan::parse(PLAN, &files[PLAN]).map_err(|e| e.to_string())?;
    let mut programs: BTreeMap<String, (DeviceProgram, Vec<usize>)> = BTreeMap::new();
    for line in &plan.devices {
        let name = line.program.to_string();
        if !programs.contains_key(&name) {
            let file = format!("{name}{PROGRAM}");
            programs.insert(name.clone(), (DeviceProgram::parse_with(&file, &files[&file], known).map_err(|e| e.to_string())?, vec![]));
        }
        programs.get_mut(&name).expect("just inserted").1.push(line.device);
    }
    let mut refused = vec![];
    for (name, (p, runs)) in &programs {
        // devices with the same program differ in their numbers only, but a group can be impossible for one of them alone
        let mut seen = HashSet::new();
        let all = runs.iter().flat_map(|d| unsupported(p, *d, emitters)).filter(|e| seen.insert(e.clone()));
        refused.extend(all.map(|e| format!("\n  {name}{PROGRAM}: {e}")));
    }
    if !refused.is_empty() {
        return Err(format!("{} instructions cannot be built:{}", refused.len(), refused.concat()));
    }
    let source = |(name, (p, runs)): (&String, &(DeviceProgram, Vec<usize>))| {
        let text = Emit::new(p, runs, emitters).file(name, plan.devices.len(), &returns).map_err(|e| format!("{name}{PROGRAM}: {e}"))?;
        Ok::<_, String>((name.clone(), text))
    };
    Ok(Sources { system: Fingerprint::of(&text), programs: programs.iter().map(source).collect::<Result<_, _>>()? })
}

/// What is the same for groups of devices: the devices, and their common value.
pub(crate) type Cases<T> = Vec<(Vec<usize>, T)>;

/// The operands, by their numbers, of which a device reads only some cells.
type Cuts = Vec<(usize, Cases<Vec<Range<usize>>>)>;

pub(crate) struct Emit<'a> {
    pub(crate) program: &'a DeviceProgram,
    emitters: &'a Emitters,
    /// The devices that run the program.
    runs: &'a [usize],
    names: HashMap<&'a ValueName, String>,
    text: String,
    /// Whether the source uses the number of the device.
    numbered: bool,
}

impl<'a> Emit<'a> {
    fn new(program: &'a DeviceProgram, runs: &'a [usize], emitters: &'a Emitters) -> Emit<'a> {
        // the output of a line of another program is not on this device
        let own = program.steps.iter().filter(|s| s.section == program.section);
        Emit { program, emitters, runs, names: names(own.flat_map(|s| s.placed.instr.outs()).map(|o| &o.name)), text: String::new(), numbered: false }
    }

    fn file(mut self, name: &str, devices: usize, returns: &Value) -> Result<String, String> {
        let p = self.program;
        let last = last_uses(p);
        for (k, s) in p.steps.iter().enumerate() {
            let of = s.section.iter().filter(|_| s.section != p.section).map(|n| format!("{n}/")).collect::<String>();
            self.line(1, &format!("// {of}{s}"));
            self.step(s)?;
            // in the order of the program, so that the source is always the same
            let mut done: Vec<_> = last.iter().filter(|(_, l)| **l == k).filter_map(|(v, _)| self.names.get(*v)).cloned().collect();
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
                loads.push(format!("({:?}, &{:?})", input_name(p, source), whole_shape(&s.placed.instr.out.ty)?));
            }
        }
        let has = |what: &str| self.text.contains(what);
        let uses: Vec<_> = [("Call", has("&Call {")), ("Device", true), ("Format", has("Format::")), ("Program", true), ("ReduceOp", has("ReduceOp::")), ("Tensor", true), ("Transport", has("dyn Transport"))]
            .into_iter()
            .filter(|u| u.1)
            .map(|u| u.0)
            .chain(has("map_err(at(").then_some("at"))
            .chain(has("id: &id(").then_some("id"))
            .chain(has(" = round(").then_some("round"))
            .chain(has("= row(").then_some("row"))
            .collect();
        let number = if self.numbered { "    let device = d.number;\n\n" } else { "" };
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

fn main() -> std::process::ExitCode {{
    moonlet_device::main(&PROGRAM, lines)
}}

fn lines({d}: &mut Device) -> Result<Option<Tensor>, String> {{
{number}{}}}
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
    pub(crate) fn cases<T: PartialEq>(&self, f: impl Fn(usize) -> Result<T, String>) -> Result<Cases<T>, String> {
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

    fn local(&self, ty: &Type) -> Result<Vec<usize>, String> {
        self.program.machine.local_shape(ty).map_err(|e| e.to_string())
    }

    fn shape_of(&self, v: &ValueName) -> Result<Vec<usize>, String> {
        self.local(self.program.type_of(v).ok_or_else(|| format!("no instruction of this program makes {v}"))?)
    }

    fn step(&mut self, s: &'a Step) -> Result<(), String> {
        let (op, out) = (&s.placed.instr.op, &s.placed.instr.out);
        if let (Kind::Move { x, .. }, false) = (op.kind(), s.receives) {
            return self.give(s, x);
        }
        let (id, y, shape) = (s.id(), self.names[&out.name].clone(), self.local(&out.ty)?);
        let fits = |made: &[usize]| fits(&id.to_string(), made, &shape);
        match op.kind() {
            Kind::Load { source, .. } => {
                let cases = self.cases(|d| block(&self.program.machine, &out.ty, self.program.local(d).map_err(|e| e.to_string())?))?;
                for (_, b) in &cases {
                    fits(&lens(b))?;
                }
                self.choose(1, "block", &strings(cases, |b| format!("{b:?}")));
                self.line(1, &format!("let {y} = d.load({:?}, &{:?}, &block, \"{}\").map_err(at(\"{id}\"))?;", input_name(self.program, source), whole_shape(&out.ty)?, out.ty.elem));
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
            Kind::Send { x, .. } | Kind::Move { x, .. } => {
                let ends = self.groups(s)?;
                fits(&if s.receives { shape.clone() } else { self.shape_of(x)? })?;
                self.choose(1, "group", &strings(ends, |g| format!("{g:?}")));
                let call = self.call(s);
                match s.receives {
                    true => self.line(1, &format!("let {y} = d.net.recv({call}, &{shape:?}).map_err(at(\"{id}\"))?;")),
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
        i.op.inputs().first().filter(|_| matches!(i.op.kind(), Kind::Collective(_))).and_then(|v| self.program.type_of(v)).unwrap_or(&i.out.ty)
    }

    /// The sending side of a `move`: every receiver gets its block of the whole value.
    fn give(&mut self, s: &Step, x: &ValueName) -> Result<(), String> {
        let (id, held) = (s.id(), self.shape_of(x)?);
        let [device] = self.runs else { return Err(format!("{id}: several devices would send the same value")) };
        for (to, block) in moved(self.program, s, *device)? {
            if block.iter().zip(&held).any(|(b, n)| b.end > *n) || block.len() != held.len() {
                return Err(format!("{id}: {block:?} is not inside {x}, which has the shape {held:?}"));
            }
            self.numbered = true;
            let call = format!("&Call {{ id: &id(\"{id}\"), group: &[device, {to}], device, format: {} }}", form(&s.placed.instr.out.ty));
            self.line(1, &format!("d.net.send({call}, &{}.block(&{block:?})).map_err(at(\"{id}\"))?;", self.names[x]));
        }
        Ok(())
    }

    /// The devices that communicate in a line; for a `move` that is received, the two ends of the message.
    fn groups(&self, s: &Step) -> Result<Cases<Vec<usize>>, String> {
        self.cases(|d| {
            let all = self.program.members(s, d).map_err(|e| e.to_string())?.ok_or_else(|| format!("{}: no group", s.id()))?;
            Ok(if matches!(s.placed.instr.op.kind(), Kind::Move { .. }) { vec![all[0], d] } else { all })
        })
    }

    fn call(&mut self, s: &Step) -> String {
        self.numbered = true;
        format!("&Call {{ id: &id(\"{}\"), group: &group, device, format: {} }}", s.id(), form(self.sent(s)))
    }

    pub(crate) fn all_reduce(&mut self, s: &Step) -> Result<(), String> {
        let (op, (id, y, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, ReduceOp::Sum) = (&op.operands()[0].value, op.reduce_op().map_err(|e| e.to_string())?);
        fits(&id, &self.shape_of(x)?, &shape)?;
        self.collective(s, x, &y, |call, x| format!("d.net.all_reduce({call}, ReduceOp::Sum, &{x})"))
    }

    pub(crate) fn all_gather(&mut self, s: &Step) -> Result<(), String> {
        let (op, (id, y, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, axis, order) = (&op.operands()[0].value, op.axis("axis").map_err(|e| e.to_string())?, op.order().ok_or("no order=")?);
        let k = s.placed.instr.out.ty.axes.iter().position(|a| a.name == *axis).ok_or_else(|| format!("no axis {axis}"))?;
        let mut made = self.shape_of(x)?;
        made[k] *= order.len();
        fits(&id, &made, &shape)?;
        self.collective(s, x, &y, |call, x| format!("d.net.all_gather({call}, {k}, &{order:?}, &{x})"))
    }

    /// A standard collective. A device that a stage does not list is alone and keeps its value.
    fn collective(&mut self, s: &Step, x: &ValueName, y: &str, call: impl Fn(&str, &str) -> String) -> Result<(), String> {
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
    pub(crate) fn site(&self, s: &Step) -> Result<(String, String, Vec<usize>), String> {
        let out = &s.placed.instr.out;
        Ok((s.id().to_string(), self.names[&out.name].clone(), self.local(&out.ty)?))
    }

    /// The shape of what is read of every operand, and the cells of those of which only a part is read.
    pub(crate) fn reads(&self, s: &Step) -> Result<(Vec<Vec<usize>>, Cuts), String> {
        let c = &s.placed.instr.op;
        let (mut cuts, mut inputs) = (vec![], vec![]);
        for (k, o) in c.operands().iter().enumerate() {
            let held = self.shape_of(&o.value)?;
            if o.axes.is_empty() {
                inputs.push(held);
                continue;
            }
            let cells = self.cases(|d| Compute::new(self.program, s, d)?.reads(o))?;
            let read = lens(&cells[0].1);
            if cells.iter().any(|(_, r)| lens(r) != read) {
                return Err(format!("{}: devices with the same program read different shapes of {}", s.id(), o.value));
            }
            if read != held {
                cuts.push((k, cells));
            }
            inputs.push(read);
        }
        Ok((inputs, cuts))
    }

    /// Defines `in0`, `in1`, … as what is read of the operands, inside of a block.
    pub(crate) fn bring(&mut self, s: &Step, cuts: Cuts) {
        let operands = s.placed.instr.op.operands();
        let tuple = |all: Vec<String>| if let [one] = &all[..] { one.clone() } else { format!("({})", all.join(", ")) };
        // all values are read in one line, before any other name is defined
        let numbers = (0..operands.len()).map(|k| format!("in{k}")).collect();
        self.line(2, &format!("let {} = {};", tuple(numbers), tuple(operands.iter().map(|o| format!("&{}", self.names[&o.value])).collect())));
        for (k, cells) in cuts {
            self.choose(2, "cells", &strings(cells, |c| format!("{c:?}")));
            self.line(2, &format!("let in{k} = &in{k}.block(&cells);"));
        }
    }

    /// Code that somebody else wrote for an instruction. It sees only the pieces that it needs, and of the devices only the group.
    fn given(&mut self, s: &Step, emitter: &dyn Emitter) -> Result<(), String> {
        let c = &s.placed.instr.op;
        let collective = matches!(c.kind(), Kind::Collective(_));
        let (inputs, cuts) = self.reads(s)?;
        let outs: Vec<_> = s.placed.instr.outs().collect();
        let outputs = outs.iter().map(|o| self.local(&o.ty)).collect::<Result<Vec<_>, _>>()?;
        let text = emitter.write(&Site { op: c, inputs, outputs: outputs.clone(), out: &s.placed.instr.out.ty }).map_err(|e| format!("{}: {e}", s.id()))?;
        let tuple = |all: Vec<String>| if let [one] = &all[..] { one.clone() } else { format!("({})", all.join(", ")) };
        let made: Vec<_> = outs.iter().map(|o| self.names[&o.name].clone()).collect();
        let (made_as, id) = (tuple(made.clone()), s.id());
        if collective {
            let groups = self.groups(s)?;
            let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
            self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
            let types = tuple(vec!["Tensor".to_string(); outs.len()]);
            self.line(1, &format!("let {made_as} = (|net: &mut dyn Transport, call: &Call| -> Result<{types}, String> {{"));
        } else {
            self.line(1, &format!("let {made_as} = {{"));
        }
        self.bring(s, cuts);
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
    fn fill(&mut self, s: &Step, ty: &Type, y: &str, shape: &[usize]) -> Result<(), String> {
        if !ty.axes.iter().any(|a| matches!(a.size, Size::Padded { .. })) {
            return Ok(());
        }
        let cells = self.cases(|d| Compute::new(self.program, s, d)?.actual(ty))?;
        self.line(1, &format!("let {y} = {{"));
        self.choose(2, "cells", &strings(cells, |c| format!("{c:?}")));
        self.line(2, &format!("let mut y = Tensor::full(vec!{shape:?}, {:?});", fill_value(ty)?));
        self.line(2, &format!("y.put(&{:?}, &{y}.block(&cells));", vec![0; shape.len()]));
        self.line(2, "y");
        self.line(1, "};");
        Ok(())
    }

    pub(crate) fn pad(&mut self, s: &Step) -> Result<(), String> {
        let Some(c) = s.placed.instr.op.computes("pad") else { return Err("not a pad".to_string()) };
        let (_, y, shape) = self.site(s)?;
        let (x, from) = (&c.operands()[0].value, self.shape_of(&c.operands()[0].value)?);
        let cells = self.cases(|d| pad_cells(&Compute::new(self.program, s, d)?, &from))?;
        self.copy(x, &from, &y, &shape, &cells, &format!("{:?}", c.number("value").map_err(|e| e.to_string())? as f64));
        Ok(())
    }

    pub(crate) fn trim(&mut self, s: &Step) -> Result<(), String> {
        let Some(c) = s.placed.instr.op.computes("trim") else { return Err("not a trim".to_string()) };
        let (id, y, shape) = self.site(s)?;
        let (x, axis, from) = (&c.operands()[0].value, c.axis("axis").map_err(|e| e.to_string())?, self.shape_of(&c.operands()[0].value)?);
        let cells = self.cases(|d| Ok(trim_cells(&Compute::new(self.program, s, d)?, axis, &from)))?;
        cells.iter().try_for_each(|(_, c)| fits(&id, &lens(c), &shape))?;
        self.copy(x, &from, &y, &shape, &cells, "0.0");
        Ok(())
    }

    /// Copies a block of cells of `x` to the start of a new value that is filled with `fill`.
    fn copy(&mut self, x: &ValueName, from: &[usize], y: &str, shape: &[usize], cells: &Cases<Vec<Range<usize>>>, fill: &str) {
        self.line(1, &format!("let {y} = {{"));
        self.line(2, &format!("let x = {}.data();", self.names[x]));
        let (mut ranges, mut read, mut write) = (vec![], vec![], vec![]);
        for axis in 0..from.len() {
            let each = self.regroup(cells, |c| c[axis].clone());
            read.push(format!("i{axis}"));
            let (range, start) = match &each[..] {
                [(_, r)] => (format!("{r:?}"), r.start.to_string()),
                _ => {
                    self.choose(2, &format!("(from{axis}, to{axis})"), &strings(each, |r| format!("({}, {})", r.start, r.end)));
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
        self.line(2, &format!("let mut y = vec![{fill}; {}];", shape.iter().product::<usize>()));
        for (axis, r) in ranges.iter().enumerate() {
            self.line(2 + axis, &format!("for i{axis} in {r} {{"));
        }
        self.line(2 + from.len(), &format!("y[{}] = x[{}];", index(&write, shape), index(&read, from)));
        (2..2 + from.len()).rev().for_each(|n| self.line(n, "}"));
        self.line(2, &format!("Tensor::new(vec!{shape:?}, y)"));
        self.line(1, "};");
    }

    /// The cases of a part of a value.
    pub(crate) fn regroup<T, U: PartialEq>(&self, cases: &Cases<T>, part: impl Fn(&T) -> U) -> Cases<U> {
        let of = |d: usize| cases.iter().find(|c| c.0.contains(&d)).map(|c| part(&c.1)).ok_or_else(String::new);
        self.cases(of).expect("every device has a case")
    }
}

/// The format of a type in the source.
fn form(ty: &Type) -> String {
    format!("Format::standard(\"{}\")", ty.elem)
}

/// A mistake here would give wrong numbers instead of an error.
fn fits(id: &str, made: &[usize], shape: &[usize]) -> Result<(), String> {
    if made == shape { Ok(()) } else { Err(format!("{id}: the result would have the shape {made:?} instead of {shape:?}")) }
}

fn lens(block: &[Range<usize>]) -> Vec<usize> {
    block.iter().map(|r| r.len()).collect()
}

pub(crate) fn strings<T>(cases: Cases<T>, text: impl Fn(&T) -> String) -> Cases<String> {
    cases.into_iter().map(|(d, x)| (d, text(&x))).collect()
}

/// The place of a cell in row-major order: `(i0 * 3 + i1) * 4 + i2`.
fn index(at: &[String], shape: &[usize]) -> String {
    let all = at.iter().zip(shape).enumerate();
    all.fold(String::new(), |outer, (k, (i, n))| match (k, n) {
        (0, _) => i.clone(),
        (_, 1) => format!("{outer} + {i}"),
        (1, _) => format!("{outer} * {n} + {i}"),
        _ => format!("({outer}) * {n} + {i}"),
    })
}

/// A Rust name for every value: `y.p` is `y_p`. If two values would get the same name, the later one gets a number.
fn names<'a>(values: impl Iterator<Item = &'a ValueName>) -> HashMap<&'a ValueName, String> {
    let mut used: HashSet<String> = TAKEN.split_whitespace().map(|s| s.to_string()).collect();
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
        let names = names(values.iter());
        let got: Vec<_> = values.iter().map(|v| names[v].as_str()).collect();
        assert_eq!(got, ["y_p", "y_p_2", "W", "match_2", "d_2", "v_", "v2x", "v__2", "a_1_to1", "Some_2"]);
    }

    #[test]
    fn places_of_cells() {
        let i = |n| (0..n).map(|k| format!("i{k}")).collect::<Vec<_>>();
        assert_eq!(index(&i(1), &[5]), "i0");
        assert_eq!(index(&i(2), &[5, 1]), "i0 + i1");
        assert_eq!(index(&i(3), &[2, 3, 4]), "(i0 * 3 + i1) * 4 + i2");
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
        let e = sources(&split(text)).unwrap_err();
        assert!(e.starts_with("2 instructions cannot be built:\n  p0.prog: chip:h1: hop: not implemented; there are matmul, mul, add,"), "{e}");
        assert!(e.contains("\n  p0.prog: chip:h2: hop: not implemented"), "{e}");
    }

    #[test]
    fn the_folder_is_checked() {
        let mut files = split(include_str!("../../../../examples/matmul-2-chips.system.moonlet"));
        files.remove("p0.prog");
        assert!(sources(&files).unwrap_err().contains("p0.prog, which is missing"));
    }
}
