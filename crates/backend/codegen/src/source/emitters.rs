//! What writes the source of each instruction.

use crate::emit::loops::Find;
use crate::emit::Emit;
use crate::Error;
use moonlet::ops::{self, Def, Kind};
use moonlet::{DType, Op, Type};
use moonlet_cpu::loops::{Applied, Best, Lines, Lookup, Plan, Selected, Update};
use moonlet_cpu::PlanError;
use moonlet_runtime::{standard_codec, Backend, Codec, CodecError, Compute, EntryError, Exchange, Meeting, OpTable, Reason, Tensor, Transport, Unsupported};
use moonlet_split::{DeviceProgram, Step};

/// What code for an instruction can know: the sizes on one device.
pub struct Site<'a> {
    pub op: &'a Op,
    /// The shape of what this device reads of every operand.
    pub inputs: Vec<Vec<usize>>,
    pub outputs: Vec<Vec<usize>>,
    /// The type of the first result, to find the position of an axis.
    pub out: &'a Type,
}

/// Writes Rust source for one instruction. [`Emitters::add_fn`] makes one from a closure.
///
/// The source consists of statements that end with the result, a `Tensor`, or a tuple of them if there are several results.
/// The operands are there as `in0`, `in1`, …, of the type `&Tensor`, already cut to what this device reads. The code is put into
/// a function of its own, which all lines with the same code share. Besides the prelude of Rust it can use only `Tensor`. What it leaves in the padded cells of a result does not
/// matter: the 0 that the type says is written there afterwards.
///
/// For a collective instruction there are also `net`, a `&mut dyn Transport`, and `call`, a `&Call` with the group. `?` passes on
/// an error of `net`, or any other one.
pub trait Emitter: Send + Sync {
    /// Like [`Backend::supports`]. Nobody asks this about a collective instruction.
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }

    fn write(&self, site: &Site) -> Result<String, Reason>;
}

/// A closure writes every line of its instruction.
impl<F: Fn(&Site) -> Result<String, Reason> + Send + Sync> Emitter for F {
    fn write(&self, site: &Site) -> Result<String, Reason> {
        self(site)
    }
}

pub(crate) enum Writer {
    /// Writes to the source itself, and knows about the devices.
    BuiltIn(Box<dyn BuiltInEmitter>),
    Given(Box<dyn Emitter>),
}

/// With the loops of `moonlet-cpu`.
pub(crate) trait BuiltInEmitter: Send + Sync {
    fn supports(&self, c: &Compute) -> Result<(), PlanError>;
    fn write(&self, e: &mut Emit, s: &Step) -> Result<(), Error>;
}

/// What finds the loops, or why there are none, and what writes them.
impl<P, W: Fn(&mut Emit, &Step, Find<P>) -> Result<(), Error> + Send + Sync> BuiltInEmitter for (Find<P>, W) {
    fn supports(&self, c: &Compute) -> Result<(), PlanError> {
        self.0(c).map(drop)
    }

    fn write(&self, e: &mut Emit, s: &Step) -> Result<(), Error> {
        self.1(e, s, self.0)
    }
}

impl Writer {
    fn own<P: 'static>(plan: Find<P>, write: impl Fn(&mut Emit, &Step, Find<P>) -> Result<(), Error> + Send + Sync + 'static) -> Writer {
        Writer::BuiltIn(Box::new((plan, write)))
    }

    /// Needs no loops of `moonlet-cpu`.
    fn alone(write: fn(&mut Emit, &Step) -> Result<(), Error>) -> Writer {
        Writer::own(|_| Ok(()), move |e, s, _| write(e, s))
    }
}

/// What writes the source of each instruction. A program with an instruction that has no entry is refused before anything is written.
pub struct Emitters {
    computed: OpTable<Writer>,
    collective: OpTable<Writer>,
}

impl Emitters {
    /// Everything that `moonlet-cpu` computes, with the same results, and `all_reduce`, `all_gather` and `all_to_all`.
    pub fn standard() -> Emitters {
        let (mut computed, mut collective) = (OpTable::default(), OpTable::default());
        let add = |to: &mut OpTable<_>, name, writer| to.add(ops::find(name).expect("a standard instruction"), writer).expect("different names");
        let mut own = |name, writer| add(&mut computed, name, writer);
        own("matmul", Writer::own(Plan::contracted, |e, s, p| e.cells(s, p, "{y} += {a} * {b};")));
        own("mul", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = {a} * {b};")));
        own("add", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = {a} + {b};")));
        own("sub", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = {a} - {b};")));
        own("div", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = {a} / {b};")));
        own("reciprocal", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.recip();")));
        own("scale", Writer::own(Plan::one, |e, s, p| e.with_number(s, p, |x, by| format!("{x} * {by}"))));
        own("offset", Writer::own(Plan::one, |e, s, p| e.with_number(s, p, |x, by| format!("{x} + {by}"))));
        own("maximum", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = maximum({a}, {b});")));
        own("minimum", Writer::own(Plan::two, |e, s, p| e.cells(s, p, "{y} = minimum({a}, {b});")));
        own("clamp_min", Writer::own(Plan::one, |e, s, p| e.with_number(s, p, |x, by| format!("maximum({x}, {by})"))));
        own("clamp_max", Writer::own(Plan::one, |e, s, p| e.with_number(s, p, |x, by| format!("minimum({x}, {by})"))));
        own("sqrt", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.sqrt();")));
        own("exp", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.exp();")));
        own("log", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.ln();")));
        own("erf", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = erf({a});")));
        own("cos", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.cos();")));
        own("sin", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a}.sin();")));
        own("causal_inf", Writer::own(Plan::three, |e, s, p| e.cells(s, p, "{y} = if {c} <= {b} { {a} } else { f64::NEG_INFINITY };")));
        own("causal_zero", Writer::own(Plan::three, |e, s, p| e.cells(s, p, "{y} = if {c} <= {b} { {a} } else { 0.0 };")));
        own("silu", Writer::own(Plan::one, |e, s, p| e.cells(s, p, "{y} = {a} / (1.0 + (-{a}).exp());")));
        own("convert", Writer::own(Plan::one, |e, s, p| e.same(s, p)));
        own("copy", Writer::own(Plan::one, |e, s, p| e.same(s, p)));
        own("rename", Writer::own(Plan::renamed, |e, s, p| e.same(s, p)));
        for name in ["unflatten", "flatten"] {
            own(name, Writer::own(Plan::regrouped, |e, s, p| e.same(s, p)));
        }
        own("select", Writer::own(Selected::entry, |e, s, p| e.select(s, p)));
        own("cut", Writer::own(Selected::cut, |e, s, p| e.select(s, p)));
        own("join", Writer::own(Selected::joined, |e, s, p| e.join(s, p)));
        own("amax", Writer::own(Lines::extreme, |e, s, p| e.amax(s, p)));
        own("topk", Writer::own(Best::of, |e, s, p| e.topk(s, p)));
        own("sum", Writer::own(Plan::summed, |e, s, p| e.cells(s, p, "{y} += {a};")));
        own("sumsq", Writer::own(Plan::summed, |e, s, p| e.cells(s, p, "{y} += {a} * {a};")));
        own("rmsnorm_apply", Writer::own(Applied::of, |e, s, p| e.rmsnorm_apply(s, p)));
        own("softmax", Writer::own(Lines::over, |e, s, p| e.softmax(s, p)));
        own("rmsnorm", Writer::own(Lines::over, |e, s, p| e.rmsnorm(s, p)));
        own("rotate_half", Writer::own(Lines::halves, |e, s, p| e.rotate_half(s, p)));
        own("lookup", Writer::own(Lookup::of, |e, s, p| e.lookup(s, p)));
        own("update", Writer::own(Update::of, |e, s, p| e.update(s, p)));
        own("position", Writer::alone(|e, s| e.position(s)));
        own("pad", Writer::alone(|e, s| e.pad(s)));
        own("trim", Writer::alone(|e, s| e.trim(s)));
        add(&mut collective, "all_reduce", Writer::alone(|e, s| e.all_reduce(s)));
        add(&mut collective, "all_gather", Writer::alone(|e, s| e.all_gather(s)));
        add(&mut collective, "all_to_all", Writer::alone(|e, s| e.all_to_all(s)));
        Emitters { computed, collective }
    }

    /// An error if there is one with the same name.
    pub fn add(&mut self, def: impl Into<Def>, emitter: impl Emitter + 'static) -> Result<(), EntryError> {
        self.computed.add(def, Writer::Given(Box::new(emitter)))
    }

    /// Like [`Emitters::add`], for a function that supports every line of the instruction.
    pub fn add_fn(&mut self, def: impl Into<Def>, write: impl Fn(&Site) -> Result<String, Reason> + Send + Sync + 'static) -> Result<(), EntryError> {
        self.add(def, write)
    }

    /// An error if there is one with the same name.
    pub fn add_exchange(&mut self, def: impl Into<Def>, write: impl Fn(&Site) -> Result<String, Reason> + Send + Sync + 'static) -> Result<(), EntryError> {
        self.collective.add(def, Writer::Given(Box::new(write)))
    }

    pub(crate) fn computed(&self, op: &Op) -> Result<&Writer, EntryError> {
        self.computed.get(op)
    }

    pub(crate) fn collective(&self, op: &Op) -> Result<&Writer, EntryError> {
        self.collective.get(op)
    }

    /// The lines whose code somebody else writes and that have an axis with an upper bound. Such code needs numbers, but this size is known only
    /// when the program starts.
    pub(super) fn given_sizes(&self, p: &DeviceProgram) -> Vec<Unsupported> {
        let bounded = |ty: &Type| ty.axes.iter().any(|a| a.size.bound().is_some());
        let values = p.values();
        let given = |s: &&Step| {
            let i = &s.placed.instr;
            let writer = match i.op.kind() {
                Kind::Compute => self.computed(&i.op),
                Kind::Collective(_) => self.collective(&i.op),
                _ => return false,
            };
            matches!(writer, Ok(Writer::Given(_))) && (i.outs().any(|v| bounded(&v.ty)) || i.op.inputs().into_iter().filter_map(|v| values.get(v)).any(|v| bounded(&v.ty)))
        };
        p.steps.iter().filter(given).map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::GivenSizes.into() }).collect()
    }
}

/// Stands for an exchange of which there is only the source.
struct Source;

impl Exchange for Source {
    fn supports(&self, _: &Op) -> Result<(), Reason> {
        Ok(())
    }

    fn run(&self, _: &Meeting, _: &[&Tensor], _: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        Err("this only writes source".into())
    }
}

/// This backend is only asked what it supports. It computes nothing.
impl Backend for Emitters {
    fn name(&self) -> &str {
        "build"
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        match self.computed.get(c.op)? {
            Writer::BuiltIn(o) => Ok(o.supports(c)?),
            Writer::Given(e) => e.supports(c),
        }
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        match self.collective.get(op) {
            Ok(_) => Ok(&Source),
            Err(e) if self.collective.has(op.mnemonic()) => Err(e.into()),
            Err(_) => Err(Error::NoExchange.into()),
        }
    }

    /// A codec that somebody adds to a backend is not a part of the executables.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        standard_codec(dtype).map(|c| c as &dyn Codec).map_err(|_| CodecError::NotBuilt { dtype: dtype.name().to_string() })
    }

    fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, Reason> {
        Err("this only writes source".into())
    }

    /// An executable has every value in the memory of the host.
    fn imitates_memories(&self) -> bool {
        true
    }
}
