//! Device program → Rust source. [`Emit`] writes one program, line by line.
//!
//! `file` puts everything together, `names` finds names for values and functions, and `cases` has what depends on the device. The others write instructions: `cells`, `lines` and
//! `lookup` with the loops of `loops`, `blocks` and `exchange` without, and `given` those that somebody else wrote.

mod blocks;
mod cases;
mod cells;
mod exchange;
mod file;
mod given;
mod lines;
mod lookup;
pub(crate) mod loops;
mod names;

pub(crate) use names::plain;

use cases::Cases;

use crate::numbers::{Bounded, Formulas, Num, Span, Used};
use crate::source::{Emitters, Writer};
use crate::Error;
use moonlet::ops::Kind;
use moonlet::{at_entry, dtype, Type, Value, ValueName};
use moonlet_runtime::{block, whole_shape, Compute};
use moonlet_split::{DeviceProgram, Step, Values};
use names::{names, Functions};
use std::collections::{HashMap, HashSet};

/// The operands, by their numbers, of which a device reads only some cells.
type Cuts = Vec<(usize, Cases<Vec<Span>>)>;

/// The program with one choice of sizes, and the table of its values, since every line is looked at for every device.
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
    /// The values of `program`.
    values: Values<'a>,
    /// One for each of the sizes that are tried for the axes with an upper bound.
    versions: Vec<Version<'a>>,
    bounded: &'a Bounded,
    pub(crate) formulas: Formulas<'a>,
    /// The number of the step that is written now.
    at: usize,
    emitters: &'a Emitters,
    /// The devices that run the program.
    runs: &'a [usize],
    names: HashMap<&'a ValueName, String>,
    /// The last line that reads each value, as the interpreter counts it.
    last: HashMap<&'a ValueName, usize>,
    /// The values that the source sets.
    set: HashSet<String>,
    functions: Functions,
    /// The text of the function that is written now.
    text: String,
    /// Whether `text` uses the number of the device.
    numbered: bool,
}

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
        Emit { program, values: program.values(), versions: versions.iter().map(Version::new).collect(), bounded, formulas: Formulas::new(bounded), at: 0, emitters, runs, names, last: program.last_uses(), set: HashSet::new(), functions: Functions::default(), text: String::new(), numbered: false }
    }

    /// What `write` writes, kept apart from the function that is written now.
    fn aside(&mut self, write: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<Aside, Error> {
        let (text, numbered, sizes) = (std::mem::take(&mut self.text), std::mem::take(&mut self.numbered), self.formulas.swap(Used::new()));
        write(self)?;
        let text = std::mem::replace(&mut self.text, text);
        let sizes = self.formulas.within(self.formulas.swap(sizes), &text);
        Ok(Aside { text, numbered: std::mem::replace(&mut self.numbered, numbered), sizes })
    }

    /// Writes a function for the line `s`, and returns the call. In the body, which `write` writes, the operands are `in0`, `in1`, …, and a
    /// collective also has `net` and `call`.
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

    /// An error if a line makes another shape than its type has. Without it, the executable would give wrong numbers.
    fn fits(&self, s: &Step, made: &[Num], shape: &[Num]) -> Result<(), Error> {
        let largest = |all: &[Num]| all.iter().map(Num::largest).collect();
        if made == shape { Ok(()) } else { Err(Error::Shape { made: largest(made), expected: largest(shape) }.at(s.id())) }
    }

    fn keep(&mut self, v: &ValueName, made: &str) {
        let y = self.names[v].clone();
        self.line(1, &format!("v.{y}.set({made});"));
        self.set.insert(y);
    }

    /// Keeps a result, rounded to its element type as the interpreter does.
    fn rounded(&mut self, s: &Step, o: &Value, made: &str) {
        match o.ty.elem == dtype::f64() {
            true => self.keep(&o.name, made),
            false => self.keep(&o.name, &format!("round({made}, \"{}\").map_err(at(\"{}\"))?", o.ty.elem, s.id())),
        }
    }

    pub(crate) fn put_both(&mut self, s: &Step, made: &str) {
        self.line(1, &format!("let (made0, made1) = {made};"));
        s.placed.instr.outs().zip(["made0", "made1"]).for_each(|(o, name)| self.rounded(s, o, name));
    }

    pub(crate) fn put(&mut self, s: &Step, made: &str) {
        self.rounded(s, &s.placed.instr.out, made);
    }

    pub(crate) fn line(&mut self, indent: usize, text: &str) {
        self.text.push_str(&"    ".repeat(indent));
        self.text.push_str(text);
        self.text.push('\n');
    }

    /// What `f` gives for each device that runs the program.
    pub(crate) fn cases<T: PartialEq>(&self, f: impl Fn(usize) -> Result<T, Error>) -> Result<Cases<T>, Error> {
        Cases::of(self.runs.iter().copied(), f)
    }

    /// Defines `pattern` as a value that depends on the device.
    pub(crate) fn choose(&mut self, indent: usize, pattern: &str, cases: &Cases<String>) {
        if let Some(one) = cases.one() {
            return self.line(indent, &format!("let {pattern} = {one};"));
        }
        self.numbered = true;
        self.line(indent, &format!("let {pattern} = match device {{"));
        cases.arms().for_each(|arm| self.line(indent + 1, &arm));
        self.line(indent + 1, "_ => unreachable!(\"main checks the number\"),");
        self.line(indent, "};");
    }

    /// What `f` gives for the line that is written now, in each version.
    pub(crate) fn versions<T>(&self, f: impl Fn(&Version<'a>, &'a Step) -> Result<T, Error>) -> Result<Vec<T>, Error> {
        self.versions.iter().map(|p| f(p, &p.program.steps[self.at])).collect()
    }

    /// The local shape of every result of the line that is written now.
    fn made(&self) -> Result<Vec<Vec<Num>>, Error> {
        let outs = self.program.steps[self.at].placed.instr.outs().count();
        (0..outs).map(|k| Ok(Num::all(&self.versions(|p, s| p.local_shape(&s.placed.instr.outs().nth(k).expect("the versions have the same results").ty))?))).collect()
    }

    fn shape_of(&self, v: &ValueName) -> Result<Vec<Num>, Error> {
        let of = |p: &Version| p.local_shape(&p.values.get(v).ok_or_else(|| moonlet_split::Error::NotMade { value: v.clone() })?.ty);
        Ok(Num::all(&self.versions(|p, _| of(p))?))
    }

    fn step(&mut self, s: &'a Step) -> Result<(), Error> {
        let op = &s.placed.instr.op;
        if let (Kind::Move { x, .. }, false) = (op.kind(), s.receives) {
            return self.give(s, x);
        }
        match op.kind() {
            Kind::Load { source, .. } => self.load(s, source)?,
            Kind::Compute => match self.emitters.computed(op)? {
                Writer::BuiltIn(o) => o.write(self, s)?,
                Writer::Given(e) => self.given(s, &**e)?,
            },
            Kind::Collective(_) => match self.emitters.collective(op)? {
                Writer::BuiltIn(o) => o.write(self, s)?, // the transport rounds sums
                Writer::Given(e) => self.given(s, &**e)?,
            },
            Kind::Loop { .. } => return Err(Error::Loop),
            Kind::Send { x, .. } | Kind::Move { x, .. } => self.send_or_receive(s, x)?,
        }
        Ok(())
    }

    fn load(&mut self, s: &'a Step, source: &ValueName) -> Result<(), Error> {
        let (id, out, shape) = (s.id(), &s.placed.instr.out, self.shape()?);
        let read = |s: &'a Step| {
            let read = s.placed.instr.loaded().ok_or(Error::Loop)?;
            Ok::<_, Error>((read.numbers().ok_or(Error::Loop)?, read.ty))
        };
        let cells = |p: &Version, s: &'a Step, d| {
            let (entry, ty) = read(s)?;
            Ok(at_entry(block(&p.program.machine, &ty, p.program.local(d)?)?, &entry))
        };
        let cases = self.cases(|d| Ok(Span::all(&self.versions(|p, s| cells(p, s, d))?)))?;
        let entry = read(s)?.0;
        for b in cases.values() {
            let all: Vec<_> = b.iter().map(Span::len).enumerate().filter(|(k, _)| entry.iter().all(|e| e.0 != *k)).map(|(_, n)| n).collect();
            self.fits(s, &all, &shape)?;
        }
        self.choose(1, "block", &cases.try_map(|b| self.formulas.block(&b))?);
        let whole = self.formulas.list(&Num::all(&self.versions(|_, s| Ok(whole_shape(&read(s)?.1.without_padding())?))?))?;
        // the value does not have the axes of its entry
        let without = if entry.is_empty() { String::new() } else { format!(".reshaped(vec!{})", self.formulas.list(&shape)?) };
        self.keep(&out.name, &format!("d.load({:?}, &{whole}, &block, \"{}\").map_err(at(\"{id}\"))?{without}", self.program.input_name(source), out.ty.elem));
        Ok(())
    }

    fn send_or_receive(&mut self, s: &'a Step, x: &ValueName) -> Result<(), Error> {
        let (id, out, shape) = (s.id(), &s.placed.instr.out, self.shape()?);
        let ends = self.groups(s)?;
        self.fits(s, &if s.receives { shape.clone() } else { self.shape_of(x)? }, &shape)?;
        self.choose(1, "group", &ends.map(|g| format!("{g:?}")));
        let (call, shape) = (self.call(s), self.formulas.list(&shape)?);
        match s.receives {
            true => self.keep(&out.name, &format!("d.net.recv({call}, &{shape}).map_err(at(\"{id}\"))?")),
            false => self.line(1, &format!("d.net.send({call}, &v.{}).map_err(at(\"{id}\"))?;", self.names[x])),
        }
        Ok(())
    }

    /// The local shape of the first result of the line that is written now.
    fn shape(&self) -> Result<Vec<Num>, Error> {
        Ok(self.made()?.swap_remove(0))
    }

    /// The shapes in which a line reads its operands, and the cells of those operands of which it reads only a part.
    pub(crate) fn reads(&self, s: &Step) -> Result<(Vec<Vec<Num>>, Cuts), Error> {
        let c = &s.placed.instr.op;
        let (mut cuts, mut inputs) = (vec![], vec![]);
        for (k, o) in c.operands().iter().enumerate() {
            let held = self.shape_of(&o.value)?;
            if o.axes.is_empty() {
                inputs.push(held);
                continue;
            }
            let cells = self.cases(|d| Ok(Span::all(&self.versions(|p, s| Ok(p.compute(s, d)?.reads(o)?))?)))?;
            let lens = |b: &Vec<Span>| b.iter().map(Span::len).collect::<Vec<_>>();
            let read = lens(cells.first());
            if cells.values().any(|b| lens(b) != read) {
                return Err(Error::DifferentReads { value: o.value.clone() }.at(s.id()));
            }
            if read != held {
                cuts.push((k, cells));
            }
            inputs.push(read);
        }
        Ok((inputs, cuts))
    }

    /// Cuts the operands to the cells that are read, inside of a function, where they are `in0`, `in1`, ….
    pub(crate) fn bring(&mut self, cuts: Cuts) -> Result<(), Error> {
        for (k, cells) in cuts {
            self.choose(1, "cells", &cells.try_map(|c| self.formulas.block(&c))?);
            self.line(1, &format!("let in{k} = &in{k}.block(&cells);"));
        }
        Ok(())
    }

}
