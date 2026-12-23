//! Device program → Rust source. [`Emit`] writes one program, line by line.
//!
//! `file` puts everything together, and `names` finds names for values and functions. The others write instructions: `cells`, `lines` and
//! `lookup` with the loops of `loops`, `blocks` and `exchange` without, and `given` those that somebody else wrote.

mod blocks;
mod cells;
mod exchange;
mod file;
mod given;
mod lines;
mod lookup;
mod loops;
mod names;

pub(crate) use names::plain;

use crate::numbers::{nums, spans, Bounded, Formulas, Num, Span, Used};
use crate::source::{Emitters, Writer};
use crate::Error;
use moonlet::ops::Kind;
use moonlet::{dtype, InstrRef, Type, Value, ValueName};
use moonlet_runtime::{block, input_name, last_uses, whole_shape, Compute};
use moonlet_split::{DeviceProgram, Step, Values};
use names::{names, Functions};
use std::collections::{HashMap, HashSet};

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

/// Something that is written by itself.
struct Aside {
    text: String,
    numbered: bool,
    sizes: Used,
}

impl<'a> Emit<'a> {
    pub(crate) fn new(program: &'a DeviceProgram, versions: &'a [DeviceProgram], bounded: &'a Bounded, runs: &'a [usize], emitters: &'a Emitters) -> Emit<'a> {
        // the output of a line of another program is not on this device
        let own = program.steps.iter().filter(|s| s.section == program.section);
        let names = names(own.flat_map(|s| s.placed.instr.outs()).map(|o| &o.name));
        Emit { program, values: program.values(), versions: versions.iter().map(Version::new).collect(), bounded, formulas: Formulas::new(bounded), at: 0, emitters, runs, names, last: last_uses(program), set: HashSet::new(), functions: Functions::default(), text: String::new(), numbered: false }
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

    /// The cases of a part of a value.
    pub(crate) fn regroup<T, U: PartialEq>(&self, cases: &Cases<T>, part: impl Fn(&T) -> U) -> Cases<U> {
        let of = |d: usize| cases.iter().find(|c| c.0.contains(&d)).map(|c| part(&c.1)).expect("every device has a case");
        self.cases(|d| Ok(of(d))).expect("nothing fails")
    }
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

pub(crate) fn strings<T>(cases: Cases<T>, text: impl Fn(&T) -> String) -> Cases<String> {
    cases.into_iter().map(|(d, x)| (d, text(&x))).collect()
}
