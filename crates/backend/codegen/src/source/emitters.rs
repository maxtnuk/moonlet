//! What writes the source of each instruction.

use crate::emit::Emit;
use crate::Error;
use moonlet::ops::{self, Def};
use moonlet::{DType, Op, Type};
use moonlet_cpu::loops::{Applied, Best, Lines, Lookup, Plan, Selected, Update};
use moonlet_cpu::PlanError;
use moonlet_runtime::{standard_codec, Backend, Codec, CodecError, Compute, EntryError, Exchange, Meeting, OpTable, Reason, Tensor, Transport};
use moonlet_split::Step;

/// What code for an instruction can know: the sizes on one device.
pub struct Site<'a> {
    pub op: &'a Op,
    /// The shape of what is read of every operand.
    pub inputs: Vec<Vec<usize>>,
    /// The shape of every result.
    pub outputs: Vec<Vec<usize>>,
    /// The type of the first result, for the position of an axis.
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
    /// Like [`Backend::supports`]. Not asked about collectives.
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }

    fn write(&self, site: &Site) -> Result<String, Reason>;
}

/// A closure as an [`Emitter`].
struct Function<F>(F);

impl<F: Fn(&Site) -> Result<String, Reason> + Send + Sync> Emitter for Function<F> {
    fn write(&self, site: &Site) -> Result<String, Reason> {
        self.0(site)
    }
}

type Supports = fn(&Compute) -> Result<(), PlanError>;

pub(crate) enum Writer {
    /// Writes to the source itself, and knows about the devices.
    Own(Supports, for<'a> fn(&mut Emit<'a>, &Step) -> Result<(), Error>),
    Given(Box<dyn Emitter>),
}

/// The instructions that can be built. Without an entry, a program is refused before anything is written.
pub struct Emitters {
    computed: OpTable<Writer>,
    collective: OpTable<Writer>,
}

impl Emitters {
    /// Everything that `moonlet-cpu` computes, with the same results, and `all_reduce` and `all_gather`.
    pub fn standard() -> Emitters {
        let (mut computed, mut collective) = (OpTable::default(), OpTable::default());
        let add = |to: &mut OpTable<_>, name, writer| to.add(ops::find(name).expect("a standard instruction"), writer).expect("different names");
        add(&mut computed, "matmul", Writer::Own(|c| Plan::contracted(c).map(drop), |e, s| e.cells(s, Plan::contracted, "{y} += {a} * {b};")));
        add(&mut computed, "mul", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = {a} * {b};")));
        add(&mut computed, "add", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = {a} + {b};")));
        add(&mut computed, "sub", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = {a} - {b};")));
        add(&mut computed, "div", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = {a} / {b};")));
        add(&mut computed, "scale", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.with_number(s, |x, by| format!("{x} * {by}"))));
        add(&mut computed, "offset", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.with_number(s, |x, by| format!("{x} + {by}"))));
        add(&mut computed, "maximum", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = maximum({a}, {b});")));
        add(&mut computed, "minimum", Writer::Own(|c| Plan::two(c).map(drop), |e, s| e.cells(s, Plan::two, "{y} = minimum({a}, {b});")));
        add(&mut computed, "clamp_min", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.with_number(s, |x, by| format!("maximum({x}, {by})"))));
        add(&mut computed, "clamp_max", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.with_number(s, |x, by| format!("minimum({x}, {by})"))));
        add(&mut computed, "sqrt", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a}.sqrt();")));
        add(&mut computed, "exp", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a}.exp();")));
        add(&mut computed, "log", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a}.ln();")));
        add(&mut computed, "cos", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a}.cos();")));
        add(&mut computed, "sin", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a}.sin();")));
        add(&mut computed, "causal_inf", Writer::Own(|c| Plan::three(c).map(drop), |e, s| e.cells(s, Plan::three, "{y} = if {c} <= {b} { {a} } else { f64::NEG_INFINITY };")));
        add(&mut computed, "causal_zero", Writer::Own(|c| Plan::three(c).map(drop), |e, s| e.cells(s, Plan::three, "{y} = if {c} <= {b} { {a} } else { 0.0 };")));
        add(&mut computed, "silu", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.cells(s, Plan::one, "{y} = {a} / (1.0 + (-{a}).exp());")));
        add(&mut computed, "convert", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.same(s, Plan::one)));
        add(&mut computed, "copy", Writer::Own(|c| Plan::one(c).map(drop), |e, s| e.same(s, Plan::one)));
        add(&mut computed, "rename", Writer::Own(|c| Plan::renamed(c).map(drop), |e, s| e.same(s, Plan::renamed)));
        for name in ["unflatten", "flatten"] {
            add(&mut computed, name, Writer::Own(|c| Plan::regrouped(c).map(drop), |e, s| e.same(s, Plan::regrouped)));
        }
        add(&mut computed, "select", Writer::Own(|c| Selected::entry(c).map(drop), |e, s| e.select(s, Selected::entry)));
        add(&mut computed, "cut", Writer::Own(|c| Selected::cut(c).map(drop), |e, s| e.select(s, Selected::cut)));
        add(&mut computed, "join", Writer::Own(|c| Selected::joined(c).map(drop), |e, s| e.join(s)));
        add(&mut computed, "amax", Writer::Own(|c| Lines::extreme(c).map(drop), |e, s| e.amax(s)));
        add(&mut computed, "topk", Writer::Own(|c| Best::of(c).map(drop), |e, s| e.topk(s)));
        add(&mut computed, "sum", Writer::Own(|c| Plan::summed(c).map(drop), |e, s| e.cells(s, Plan::summed, "{y} += {a};")));
        add(&mut computed, "sumsq", Writer::Own(|c| Plan::summed(c).map(drop), |e, s| e.cells(s, Plan::summed, "{y} += {a} * {a};")));
        add(&mut computed, "rmsnorm_apply", Writer::Own(|c| Applied::of(c).map(drop), |e, s| e.rmsnorm_apply(s)));
        add(&mut computed, "softmax", Writer::Own(|c| Lines::over(c).map(drop), |e, s| e.softmax(s)));
        add(&mut computed, "rmsnorm", Writer::Own(|c| Lines::over(c).map(drop), |e, s| e.rmsnorm(s)));
        add(&mut computed, "rotate_half", Writer::Own(|c| Lines::halves(c).map(drop), |e, s| e.rotate_half(s)));
        add(&mut computed, "lookup", Writer::Own(|c| Lookup::of(c).map(drop), |e, s| e.lookup(s)));
        add(&mut computed, "update", Writer::Own(|c| Update::of(c).map(drop), |e, s| e.update(s)));
        add(&mut computed, "position", Writer::Own(|_| Ok(()), |e, s| e.position(s)));
        add(&mut computed, "pad", Writer::Own(|_| Ok(()), |e, s| e.pad(s)));
        add(&mut computed, "trim", Writer::Own(|_| Ok(()), |e, s| e.trim(s)));
        add(&mut collective, "all_reduce", Writer::Own(|_| Ok(()), |e, s| e.all_reduce(s)));
        add(&mut collective, "all_gather", Writer::Own(|_| Ok(()), |e, s| e.all_gather(s)));
        Emitters { computed, collective }
    }

    /// Adds a compute instruction. An error if there is one with the same name.
    pub fn add(&mut self, def: impl Into<Def>, emitter: impl Emitter + 'static) -> Result<(), EntryError> {
        self.computed.add(def, Writer::Given(Box::new(emitter)))
    }

    /// Like [`Emitters::add`], for a function that supports every line of the instruction.
    pub fn add_fn(&mut self, def: impl Into<Def>, write: impl Fn(&Site) -> Result<String, Reason> + Send + Sync + 'static) -> Result<(), EntryError> {
        self.add(def, Function(write))
    }

    /// Adds a collective instruction. An error if there is one with the same name.
    pub fn add_exchange(&mut self, def: impl Into<Def>, write: impl Fn(&Site) -> Result<String, Reason> + Send + Sync + 'static) -> Result<(), EntryError> {
        self.collective.add(def, Writer::Given(Box::new(Function(write))))
    }

    pub(crate) fn computed(&self, op: &Op) -> Result<&Writer, EntryError> {
        self.computed.get(op)
    }

    pub(crate) fn collective(&self, op: &Op) -> Result<&Writer, EntryError> {
        self.collective.get(op)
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

/// Only to ask what is supported.
impl Backend for Emitters {
    fn name(&self) -> &str {
        "build"
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        match self.computed.get(c.op)? {
            Writer::Own(supports, _) => Ok(supports(c)?),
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
