//! What writes the source of each instruction.

use crate::emit::Emit;
use moonlet::ops::{self, Instruction};
use moonlet::{Op, Type};
use moonlet_runtime::{Backend, Compute, Exchange, Meeting, OpTable, Tensor, Transport};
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
/// a block of its own. Besides the prelude of Rust it can use only `Tensor`.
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
    /// `matmul` of two matrices, `pad` and `trim`, with the same results as `moonlet-cpu`, and `all_reduce` and `all_gather`.
    pub fn standard() -> Emitters {
        let (mut computed, mut collective) = (OpTable::default(), OpTable::default());
        let add = |to: &mut OpTable<_>, name, writer| to.add(ops::find(name).expect("a standard instruction"), writer).expect("different names");
        add(&mut computed, "matmul", Writer::Own(matrices, |e, s| e.matmul(s)));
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

/// Only the product of two matrices, `a[i, k] · b[k, j]` summed over k.
fn matrices(c: &Compute) -> Result<(), String> {
    if let [a, b] = c.op.operands() {
        c.reads(a)?;
        c.reads(b)?;
        if let ([i, k], [l, j], [n]) = (&a.axes[..], &b.axes[..], c.op.axes("contract")?) {
            if k.name == *n && l.name == *n && i.name != j.name {
                return Ok(());
            }
        }
    }
    Err("only the product of two matrices, a[i, k] · b[k, j] with contract=k, is implemented".to_string())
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

    fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, String> {
        Err("this only writes source".to_string())
    }
}
