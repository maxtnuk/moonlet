//! What writes the source of each instruction.

use crate::emit::Emit;
use moonlet::ops::{self, Instruction};
use moonlet::{DType, Op, Type};
use moonlet_cpu::loops::{applied, contracted, halves, one, over, regrouped, renamed, rows, selected, summed, two};
use moonlet_runtime::{standard_codec, Backend, Codec, CodecError, Compute, Exchange, Meeting, OpTable, Tensor, Transport};
use moonlet_split::Step;
use std::sync::Arc;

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
/// a block of its own. Besides the prelude of Rust it can use only `Tensor`. What it leaves in the padded cells of a result does not
/// matter: the 0 that the type says is written there afterwards.
///
/// For a collective instruction there are also `net`, a `&mut dyn Transport`, and `call`, a `&Call` with the group. `?` passes on
/// an error of `net`, which is a `String`.
pub trait Emitter: Send + Sync {
    /// Like [`Backend::supports`]. Not asked about collectives.
    fn supports(&self, _: &Compute) -> Result<(), String> {
        Ok(())
    }

    fn write(&self, site: &Site) -> Result<String, String>;
}

/// A closure as an [`Emitter`].
struct Function<F>(F);

impl<F: Fn(&Site) -> Result<String, String> + Send + Sync> Emitter for Function<F> {
    fn write(&self, site: &Site) -> Result<String, String> {
        self.0(site)
    }
}

type Supports = fn(&Compute) -> Result<(), String>;

pub(crate) enum Writer {
    /// Writes to the source itself, and knows about the devices.
    Own(Supports, for<'a> fn(&mut Emit<'a>, &Step) -> Result<(), String>),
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
        add(&mut computed, "matmul", Writer::Own(|c| contracted(c).map(drop), |e, s| e.cells(s, contracted, "{y} += {a} * {b};")));
        add(&mut computed, "mul", Writer::Own(|c| two(c).map(drop), |e, s| e.cells(s, two, "{y} = {a} * {b};")));
        add(&mut computed, "add", Writer::Own(|c| two(c).map(drop), |e, s| e.cells(s, two, "{y} = {a} + {b};")));
        add(&mut computed, "silu", Writer::Own(|c| one(c).map(drop), |e, s| e.cells(s, one, "{y} = {a} / (1.0 + (-{a}).exp());")));
        add(&mut computed, "convert", Writer::Own(|c| one(c).map(drop), |e, s| e.cells(s, one, "{y} = {a};")));
        add(&mut computed, "rename", Writer::Own(|c| renamed(c).map(drop), |e, s| e.cells(s, renamed, "{y} = {a};")));
        for name in ["unflatten", "flatten"] {
            add(&mut computed, name, Writer::Own(|c| regrouped(c).map(drop), |e, s| e.cells(s, regrouped, "{y} = {a};")));
        }
        add(&mut computed, "select", Writer::Own(|c| selected(c).map(drop), |e, s| e.select(s)));
        add(&mut computed, "sumsq", Writer::Own(|c| summed(c).map(drop), |e, s| e.cells(s, summed, "{y} += {a} * {a};")));
        add(&mut computed, "rmsnorm_apply", Writer::Own(|c| applied(c).map(drop), |e, s| e.rmsnorm_apply(s)));
        add(&mut computed, "softmax", Writer::Own(|c| over(c).map(drop), |e, s| e.softmax(s)));
        add(&mut computed, "rmsnorm", Writer::Own(|c| over(c).map(drop), |e, s| e.rmsnorm(s)));
        add(&mut computed, "rotate_half", Writer::Own(|c| halves(c).map(drop), |e, s| e.rotate_half(s)));
        add(&mut computed, "lookup", Writer::Own(|c| rows(c).map(drop), |e, s| e.lookup(s)));
        add(&mut computed, "pad", Writer::Own(|_| Ok(()), |e, s| e.pad(s)));
        add(&mut computed, "trim", Writer::Own(|_| Ok(()), |e, s| e.trim(s)));
        add(&mut collective, "all_reduce", Writer::Own(|_| Ok(()), |e, s| e.all_reduce(s)));
        add(&mut collective, "all_gather", Writer::Own(|_| Ok(()), |e, s| e.all_gather(s)));
        Emitters { computed, collective }
    }

    /// Adds a compute instruction. An error if there is one with the same name.
    pub fn add(&mut self, def: impl Into<Arc<dyn Instruction>>, emitter: impl Emitter + 'static) -> Result<(), String> {
        self.computed.add(def, Writer::Given(Box::new(emitter)))
    }

    /// Like [`Emitters::add`], for a function that supports every line of the instruction.
    pub fn add_fn(&mut self, def: impl Into<Arc<dyn Instruction>>, write: impl Fn(&Site) -> Result<String, String> + Send + Sync + 'static) -> Result<(), String> {
        self.add(def, Function(write))
    }

    /// Adds a collective instruction. An error if there is one with the same name.
    pub fn add_exchange(&mut self, def: impl Into<Arc<dyn Instruction>>, write: impl Fn(&Site) -> Result<String, String> + Send + Sync + 'static) -> Result<(), String> {
        self.collective.add(def, Writer::Given(Box::new(Function(write))))
    }

    pub(crate) fn computed(&self, op: &Op) -> Result<&Writer, String> {
        self.computed.get(op)
    }

    pub(crate) fn collective(&self, op: &Op) -> Result<&Writer, String> {
        self.collective.get(op)
    }
}

/// Stands for an exchange of which there is only the source.
struct Source;

impl Exchange for Source {
    fn run(&self, _: &Meeting, _: &[&Tensor], _: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        Err("this only writes source".to_string())
    }
}

/// Only to ask what is supported.
impl Backend for Emitters {
    fn name(&self) -> &str {
        "build"
    }

    fn supports(&self, c: &Compute) -> Result<(), String> {
        match self.computed.get(c.op)? {
            Writer::Own(supports, _) => supports(c),
            Writer::Given(e) => e.supports(c),
        }
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, String> {
        match self.collective.get(op) {
            Ok(_) => Ok(&Source),
            Err(e) if self.collective.has(op.mnemonic()) => Err(e),
            Err(_) => Err("the runtime has no such communication; whoever builds can add it (moonlet_codegen::Emitters::add_exchange)".to_string()),
        }
    }

    /// A codec that somebody adds to a backend is not a part of the executables.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        standard_codec(dtype).map(|c| c as &dyn Codec).map_err(|_| CodecError::NotBuilt { dtype: dtype.name().to_string() })
    }

    fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, String> {
        Err("this only writes source".to_string())
    }
}
