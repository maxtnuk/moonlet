//! A backend made of one entry per instruction.

use crate::tensor::Codecs;
use crate::{standard_codec, standard_exchange, Backend, Codec, CodecError, Compute, EntryError, Error, Exchange, Reason, Tensor};
use moonlet::ops::Def;
use moonlet::{DType, Op};

/// Something for every instruction, found by its name.
///
/// Each entry has the definition that it was written for. A file that defines the same name differently, for example with
/// another rule for an axis, is refused, because the results could be wrong without anybody noticing.
pub struct OpTable<T>(Vec<(Def, T)>);

impl<T> Default for OpTable<T> {
    fn default() -> OpTable<T> {
        OpTable(vec![])
    }
}

impl<T> OpTable<T> {
    /// An error if there is an entry with the same name.
    pub fn add(&mut self, def: impl Into<Def>, item: T) -> Result<(), EntryError> {
        let def = def.into();
        if self.has(def.name()) {
            return Err(EntryError::Twice { name: def.name().to_string() });
        }
        self.0.push((def, item));
        Ok(())
    }

    /// The entry for an instruction, or why there is none.
    pub fn get(&self, op: &Op) -> Result<&T, EntryError> {
        match self.0.iter().find(|(d, _)| d.name() == op.mnemonic()) {
            Some((d, item)) if d == op.def() => Ok(item),
            Some((d, _)) => Err(EntryError::Different { program: op.def().to_string(), implemented: d.to_string() }),
            None => Err(EntryError::Missing { known: self.0.iter().map(|(d, _)| d.name().to_string()).collect() }),
        }
    }

    /// Whether there is an entry with this name, whatever its definition.
    pub fn has(&self, name: &str) -> bool {
        self.0.iter().any(|(d, _)| d.name() == name)
    }
}

/// How one instruction is computed. [`Kernels::add_fn`] makes one from a closure.
pub trait Kernel: Send + Sync {
    /// Like [`Backend::supports`]. An instruction that is not in the table is refused without it.
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }

    /// Like [`Backend::run_multi_output`]: the local pieces of all results. Their padded cells must be the 0 that the types say; see
    /// [`Backend`].
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason>;

    /// Like [`Backend::run_reusing_inputs`]: the same results, and one can take the place of an input.
    fn run_reusing_inputs(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        self.run(c, &inputs.iter().collect::<Vec<_>>())
    }
}

/// A closure supports every line of the instruction.
impl<F: Fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, Reason> + Send + Sync> Kernel for F {
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        self(c, inputs)
    }
}

/// A backend that has a [`Kernel`] for every compute instruction and an [`Exchange`] for every collective one.
/// `moonlet_cpu::kernels` gives one to start from.
pub struct Kernels {
    name: String,
    table: OpTable<Box<dyn Kernel>>,
    exchanges: OpTable<Box<dyn Exchange>>,
    codecs: Codecs,
    imitates_memories: bool,
}

impl Kernels {
    /// A backend without compute instructions. The name is for messages.
    pub fn new(name: &str) -> Kernels {
        Kernels { name: name.to_string(), table: OpTable::default(), exchanges: OpTable::default(), codecs: Codecs::default(), imitates_memories: false }
    }

    /// Adds a compute instruction. An error if there is one with the same name.
    ///
    /// The definition is an [`OpDef`](moonlet::OpDef), or what [`moonlet::ops::find`] gives.
    pub fn add(&mut self, def: impl Into<Def>, kernel: impl Kernel + 'static) -> Result<(), EntryError> {
        self.table.add(def, Box::new(kernel))
    }

    /// Like [`Kernels::add`], for a function that supports every line of the instruction. If it does not look at padding itself, it
    /// can end with [`Compute::fill_padding`].
    pub fn add_fn(&mut self, def: impl Into<Def>, run: impl Fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, Reason> + Send + Sync + 'static) -> Result<(), EntryError> {
        self.add(def, run)
    }

    /// Adds a collective instruction. One with the name of a standard one takes its place.
    pub fn add_exchange(&mut self, def: impl Into<Def>, exchange: impl Exchange + 'static) -> Result<(), EntryError> {
        self.exchanges.add(def, Box::new(exchange))
    }

    /// Says yes to [`Backend::imitates_memories`]. `moonlet_cpu::kernels` has done so.
    pub fn imitate_memories(&mut self) {
        self.imitates_memories = true;
    }

    /// Adds an element type. An error if there is one with the same name; the standard ones are there already.
    pub fn add_codec(&mut self, dtype: impl DType + 'static, codec: impl Codec + 'static) -> Result<(), CodecError> {
        match standard_codec(&dtype) {
            Err(CodecError::Unknown { .. }) => self.codecs.add(dtype.into(), Box::new(codec)),
            _ => Err(CodecError::Twice { dtype: dtype.name().to_string() }),
        }
    }
}

impl Backend for Kernels {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        self.table.get(c.op)?.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        let [one] = <[Tensor; 1]>::try_from(self.run_multi_output(c, inputs)?).map_err(|all| Error::NotOne { found: all.len() })?;
        Ok(one)
    }

    fn run_multi_output(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        self.table.get(c.op)?.run(c, inputs)
    }

    fn run_reusing_inputs(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        self.table.get(c.op)?.run_reusing_inputs(c, inputs)
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        if self.exchanges.has(op.mnemonic()) { Ok(&**self.exchanges.get(op)?) } else { Ok(standard_exchange(op)?) }
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        match self.codecs.get(dtype) {
            Err(CodecError::Unknown { .. }) => standard_codec(dtype).map(|c| c as &dyn Codec),
            found => found,
        }
    }

    fn imitates_memories(&self) -> bool {
        self.imitates_memories
    }
}
